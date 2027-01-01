"""Train a video network on the pictures up to the release, with and without a teacher.

The teacher is the finished flight: where the ball came down at the rim, how steep,
and the chance the flight model gave it there. The student sees none of it, it only
has to guess it as well while it learns. Each game is scored by a network that never
saw it. The lowest layers stay as they came and are worked out once.

    python scripts/v2_train.py --cut release --teach 0 1 --seeds 2
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_data import CUTS, ROOT, clip, file, folds, report, rows  # noqa: E402
from v2_features import net, prepare  # noqa: E402

TEACH = ("along", "across", "angle", "sim")
LOOK = ("hands", "body")
FRAMES, SPAN = 8, 0.7
SHAPE = (len(LOOK), 2, 128, 4, 28, 28)          # views, plain and mirrored, then the layer's output


def low(rs, cut, span=SPAN):
    """Output of the frozen layers for every clip, kept on disk."""
    f = ROOT / f"data/v2/low_{cut}_{span:g}_{len(rs)}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    f.parent.mkdir(exist_ok=True)
    m, size = net("r2p1")
    m = nn.Sequential(m.stem, m.layer1, m.layer2).cuda().eval().half()
    out = np.lib.format.open_memmap(f.with_suffix(".part.npy"), "w+", np.float16, (len(rs), *SHAPE))
    t0 = time.time()

    def get(r):
        z = np.load(file(r))
        return np.stack([clip(z, v, CUTS[cut], FRAMES, span)[:, :128, :128] if v == "hands" else
                         shrink(clip(z, v, CUTS[cut], FRAMES, span)) for v in LOOK])

    with ThreadPoolExecutor(5) as ex, torch.inference_mode():
        for i in range(0, len(rs), 16):
            x = torch.from_numpy(np.stack(list(ex.map(get, rs[i:i + 16])))).cuda()
            x = torch.stack([x, x.flip(-2)], 2).flatten(0, 2)
            y = torch.cat([m(prepare(q, size).half()) for q in x.split(32)])
            out[i:i + 16] = y.view(-1, *SHAPE).cpu().numpy()
            if i % 1600 == 0:
                print(f"  frozen layers {i} of {len(rs)}, {time.time() - t0:.0f} s", flush=True)
    out.flush()
    del out
    f.with_suffix(".part.npy").replace(f)
    return np.load(f, mmap_mode="r")


def shrink(x):
    import cv2
    return np.stack([cv2.resize(q, (128, 128), interpolation=cv2.INTER_AREA) for q in x])


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        m, _ = net("r2p1")
        self.top = nn.Sequential(m.layer3, m.layer4, nn.AdaptiveAvgPool3d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(512 * len(LOOK) + 1, 64), nn.GELU(), nn.Dropout(0.3))
        self.make, self.flight = nn.Linear(64, 1), nn.Linear(64, len(TEACH))

    def forward(self, x, feet):
        f = self.top(x.flatten(0, 1)).float().view(len(x), -1)
        h = self.head(torch.cat([f, feet], 1))
        return self.make(h)[:, 0], self.flight(h)


def train(x, y, feet, goal, tr, teach, seed, a):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = Student().cuda()
    opt = torch.optim.AdamW([dict(params=m.top.parameters()), dict(params=[q for n, q in m.named_parameters() if not n.startswith("top")])], weight_decay=0.05)
    n = len(tr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 5e-4], total_steps=a.epochs * n, pct_start=0.15)
    scale = torch.amp.GradScaler()
    for e in range(a.epochs):
        m.train()
        tot, t0 = 0.0, time.time()
        for q, xb in load(x, rng.permutation(tr)[:n * a.batch], a.batch, rng):
            with torch.autocast("cuda"):
                made, path = m(xb, feet[q])
            loss = nn.functional.binary_cross_entropy_with_logits(made.float(), y[q])
            tot += loss.detach()
            g = goal[q]
            ok = ~torch.isnan(g[:, 0])
            if teach and ok.any():
                loss = loss + teach * 0.3 * nn.functional.smooth_l1_loss(path[ok].float(), g[ok])
            opt.zero_grad()
            scale.scale(loss).backward()
            scale.unscale_(opt)
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scale.step(opt)
            scale.update()
            sched.step()
        print(f"    epoch {e + 1}: loss {tot.item() / n:.3f}, {time.time() - t0:.0f} s", flush=True)
    return m


def load(x, idx, batch, rng=None):
    """Batches on the card, mirrored at random while learning."""
    parts = [idx[i:i + batch] for i in range(0, len(idx), batch)]
    flip = rng.integers(0, 2, len(x)) if rng is not None else np.zeros(len(x), int)
    get = lambda q: np.stack([x[i][:, flip[i]] for i in q])
    with ThreadPoolExecutor(3) as ex:
        jobs = [ex.submit(get, q) for q in parts[:4]]
        for n, q in enumerate(parts):
            xb = jobs[n].result()
            jobs[n] = None
            if n + 4 < len(parts):
                jobs.append(ex.submit(get, parts[n + 4]))
            yield q, torch.from_numpy(xb).cuda().float()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--cut", default="release", choices=CUTS)
    a.add_argument("--teach", type=float, nargs="+", default=[0, 1])
    a.add_argument("--span", type=float, default=SPAN, help="seconds of pictures, always eight of them")
    a.add_argument("--part", type=float, default=1.0, help="learn from only this share of the games")
    a.add_argument("--seeds", type=int, default=1)
    a.add_argument("--epochs", type=int, default=4)
    a.add_argument("--batch", type=int, default=24)
    a = a.parse_args()
    rs = rows()
    x = low(rs, a.cut, a.span)
    made, games = np.array([r["make"] for r in rs]), [r["game"] for r in rs]
    f = folds(games)
    y = torch.tensor(made, dtype=torch.float32).cuda()
    feet = torch.tensor([[(r["feet"] - 25) / 2] for r in rs], dtype=torch.float32).cuda()
    flight = np.array([[r["shot"]["rows"][-1][k] for k in TEACH] if "shot" in r else [np.nan] * len(TEACH) for r in rs], np.float32)
    for teach in a.teach:
        p, path = np.zeros((a.seeds, len(rs))), np.zeros((len(rs), len(TEACH)))
        for s in range(a.seeds):
            for k in range(5):
                tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
                if a.part < 1:
                    names = sorted({games[i] for i in tr})
                    keep = set(np.random.default_rng(s).permutation(names)[:round(a.part * len(names))])
                    tr = np.array([i for i in tr if games[i] in keep])
                goal = torch.from_numpy(np.clip((flight - np.nanmean(flight[tr], 0)) / np.nanstd(flight[tr], 0), -3, 3)).cuda()
                m = train(x, y, feet, goal, tr, teach, 10 * s + k, a).eval()    # the last epoch, not the best: that would be peeking
                got = []
                with torch.inference_mode(), torch.autocast("cuda"):
                    for q, xb in load(x, te, 48):
                        u, v = m(xb, feet[q])
                        got.append(np.hstack([torch.sigmoid(u.float())[:, None].cpu().numpy(), v.float().cpu().numpy()]))
                got = np.concatenate(got)
                p[s, te], path[te] = got[:, 0], got[:, 1:]
                report(f"{a.cut} teach {teach:g} seed {s} fold {k}", p[s, te], made[te])
            report(f"{a.cut} {a.span:g}s teach {teach:g} part {a.part:g}, {s + 1} runs", p[:s + 1].mean(0), made, f)
            if a.part < 1:
                continue
            np.savez(ROOT / f"data/v2/{a.cut}_t{teach:g}.npz", p=p[:s + 1], path=path, y=made, fold=f, clip=[r["path"] for r in rs])


if __name__ == "__main__":
    main()
