"""Train a video network end to end on the pictures up to the release.

The teacher is the finished flight: where the ball came down at the rim, how steep,
and the chance the flight model gave it there. The student sees none of it, it only has to guess it as
well while it learns. Each game is scored by a network that never saw it.

    python scripts/v2_train.py --net r2p1 --views hands body --cut release --teach 1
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
from v2_data import CUTS, ROOT, VIEWS, clip, file, folds, report, rows  # noqa: E402
from v2_features import net, prepare  # noqa: E402

TEACH = ("along", "across", "angle", "sim")


class Student(nn.Module):
    def __init__(self, name, views):
        super().__init__()
        self.body, self.size = net(name)
        wide = 768 if name == "mvit" else 512
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(wide * views + 2, 64), nn.GELU(), nn.Dropout(0.3))
        self.make, self.flight = nn.Linear(64, 1), nn.Linear(64, len(TEACH))
        early = list(self.body.conv_proj.parameters()) + [p for b in self.body.blocks[:11] for p in b.parameters()] if name == "mvit" \
            else [p for m in (self.body.stem, self.body.layer1, self.body.layer2) for p in m.parameters()]
        for p in early:             # the lowest layers see edges and motion, no need to learn those again
            p.requires_grad_(False)

    def forward(self, x, feet):
        b, v = x.shape[:2]
        f = self.body(prepare(x.flatten(0, 1), self.size)).float().view(b, -1)
        h = self.head(torch.cat([f, feet], 1))
        return self.make(h)[:, 0], self.flight(h)


def shake(x, rng):
    """Mirror, shift a little, change the light: same for every picture of a clip."""
    if rng.random() < 0.5:
        x = x[:, :, :, ::-1]
    dy, dx = rng.integers(-8, 9, 2)
    x = np.roll(x, (dy, dx), (2, 3))
    return np.clip(x.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-15, 15), 0, 255).astype(np.uint8)


def side(img, size=128):
    return img if img.shape[1] == size else np.stack([__import__("cv2").resize(q, (size, size)) for q in img])


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--net", default="r2p1")
    a.add_argument("--views", nargs="+", default=["hands", "body"], choices=VIEWS)
    a.add_argument("--cut", default="release", choices=CUTS)
    a.add_argument("--teach", type=float, default=1.0)
    a.add_argument("--epochs", type=int, default=6)
    a.add_argument("--batch", type=int, default=12)
    a.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    a.add_argument("--limit", type=int)
    a.add_argument("--name")
    a = a.parse_args()
    rs = rows()
    if a.limit:
        rs = [rs[i] for i in np.random.default_rng(0).permutation(len(rs))[:a.limit]]
    y = np.array([r["make"] for r in rs], np.float32)
    games = [r["game"] for r in rs]
    f = folds(games)
    feet = np.array([[(r["feet"] - 25) / 2, 1.0] for r in rs], np.float32)
    flight = np.array([[r["shot"]["rows"][-1][k] for k in TEACH] if "shot" in r else [np.nan] * len(TEACH) for r in rs], np.float32)
    size = 128 if a.net == "r2p1" else 160
    name = a.name or f"{a.net}_{''.join(v[0] for v in a.views)}_{a.cut}_t{a.teach:g}"
    out = ROOT / f"data/v2/{name}.npz"
    out.parent.mkdir(exist_ok=True)
    p = np.load(out)["p"] if out.exists() and not a.limit else np.full(len(rs), np.nan)
    p = p if len(p) == len(rs) else np.full(len(rs), np.nan)
    get = lambda i: np.stack([side(clip(np.load(file(rs[i])), v, CUTS[a.cut]), size) for v in a.views])
    ex = ThreadPoolExecutor(5)
    for k in a.folds:
        torch.manual_seed(k)
        rng, t0 = np.random.default_rng(k), time.time()
        tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
        mu, sd = np.nanmean(flight[tr], 0), np.nanstd(flight[tr], 0)
        goal = np.clip((flight - mu) / sd, -3, 3)
        m = Student(a.net, len(a.views)).cuda()
        low = [q for q in m.body.parameters() if q.requires_grad]
        high = [q for n, q in m.named_parameters() if not n.startswith("body")]
        opt = torch.optim.AdamW([dict(params=low, lr=5e-5), dict(params=high, lr=5e-4)], weight_decay=0.05)
        steps = a.epochs * (len(tr) // a.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 5e-4], total_steps=steps, pct_start=0.15)
        scale = torch.amp.GradScaler()

        def batches(idx, train):
            parts = [idx[i:i + a.batch] for i in range(0, len(idx), a.batch)]
            make = lambda q: np.stack([shake(get(i), np.random.default_rng(seeds[i])) if train else get(i) for i in q])
            seeds = rng.integers(0, 2**31, len(rs))
            jobs = [ex.submit(make, q) for q in parts[:4]]
            for n, q in enumerate(parts):
                x = jobs[n].result()
                jobs[n] = None
                if n + 4 < len(parts):
                    jobs.append(ex.submit(make, parts[n + 4]))
                yield q, torch.from_numpy(x).cuda(non_blocking=True)

        def guess(idx):
            m.eval()
            with torch.no_grad(), torch.autocast("cuda"):
                return np.concatenate([torch.sigmoid(m(x, torch.from_numpy(feet[q]).cuda())[0].float()).cpu().numpy() for q, x in batches(idx, False)])

        for e in range(a.epochs):
            m.train()
            tot, n = 0.0, 0
            for q, x in batches(rng.permutation(tr)[:len(tr) // a.batch * a.batch], True):
                with torch.autocast("cuda"):
                    made, path = m(x, torch.from_numpy(feet[q]).cuda())
                loss = nn.functional.binary_cross_entropy_with_logits(made.float(), torch.from_numpy(y[q]).cuda())
                tot, n = tot + loss.item(), n + 1
                g = torch.from_numpy(goal[q]).cuda()
                ok = ~torch.isnan(g[:, 0])
                if a.teach and ok.any():
                    loss = loss + a.teach * 0.3 * nn.functional.smooth_l1_loss(path[ok].float(), g[ok])
                opt.zero_grad()
                scale.scale(loss).backward()
                scale.unscale_(opt)
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                scale.step(opt)
                scale.update()
                sched.step()
            print(f"fold {k} epoch {e + 1}: train loss {tot / n:.3f}, {time.time() - t0:.0f} s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
        p[te] = guess(te)                       # after the last epoch, never the best one: that would be peeking
        report(f"{name} fold {k}", p[te], y[te])
        if not a.limit:
            np.savez(out, p=p, y=y, games=games, path=[r["path"] for r in rs])
    done = ~np.isnan(p)
    report(name, p[done], y[done])


if __name__ == "__main__":
    main()
