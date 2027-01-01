"""Learn the chance of going in from the live forecast.

First from the tracked NBA threes (tracked.py), then from broadcast clips
(replay.py). Scores are leave-one-game-out: no game is scored by a model that
has seen it. The blind games are not touched.

    python scripts/train_call.py            # score, then fit and save
"""
import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish import model as M  # noqa: E402
from swish.camera import world_sign  # noqa: E402

DEV = os.environ.get("SWISH_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
STEPS = ((0.9, "0.9"), (0.7, "0.7"), (0.5, "0.5"), (0.3, "0.3"), (0.1, "0.1"))
NETS = 6            # copies trained side by side and averaged


def usable(r):
    return "rows" in r and not r.get("lost") and r["rows"][-1]["left"] < 0.35


def table(shots):
    for r in shots:         # replays from before "off" was kept in the rows
        for q in r["rows"]:
            q.setdefault("off", r["u"][1] * world_sign(r["side"]) if "u" in r else 0)
    X = np.concatenate([[M.features(q) for q in r["rows"]] for r in shots]).astype("f4")
    n = np.array([len(r["rows"]) for r in shots])
    i = np.repeat(np.arange(len(shots)), n)
    left = np.concatenate([[q["left"] for q in r["rows"]] for r in shots])
    return X, i, left, (1 / n)[i].astype("f4")


class Nets(torch.nn.Module):
    """NETS small networks in one go."""

    def __init__(self, d, h=48):
        super().__init__()
        size = (d, h, h, 1)
        self.w = torch.nn.ParameterList(torch.nn.Parameter(torch.randn(NETS, a, b) / a ** 0.5) for a, b in zip(size, size[1:]))
        self.b = torch.nn.ParameterList(torch.nn.Parameter(torch.zeros(NETS, 1, b)) for b in size[1:])

    def forward(self, x, drop=0.0):
        x = x.expand(NETS, *x.shape[-2:]) if x.dim() == 2 else x
        for k, (w, b) in enumerate(zip(self.w, self.b)):
            x = x @ w + b
            if k < 2:
                x = torch.nn.functional.dropout(torch.tanh(x), drop, drop > 0)
        return x[..., 0]


def fit(net, X, y, w, steps, lr, decay, anchor=None, batch=2048):
    """anchor: how strongly to hold on to the weights it starts with."""
    X, y, w = (torch.tensor(np.asarray(a, "f4"), device=DEV) for a in (X, y, w))
    start = [p.detach().clone() for p in net.parameters()]
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=decay)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(steps):
        j = torch.randint(len(X), (NETS, min(batch, len(X))), device=DEV)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[j], 0.1), y[j], reduction="none")
        loss = (loss * w[j]).sum() / w[j].sum() * NETS
        if anchor:
            loss = loss + anchor * sum(((p - s) ** 2).sum() for p, s in zip(net.parameters(), start))
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return net


@torch.no_grad()
def run(net, X):
    return torch.sigmoid(net(torch.tensor(X, device=DEV)).mean(0)).cpu().numpy()


def auc(p, y):
    r = np.empty(len(p))
    r[np.argsort(p)] = np.arange(1, len(p) + 1)
    k = y.sum()
    return (r[y == 1].sum() - k * (k + 1) / 2) / k / (len(y) - k)


def report(name, p, y, i, left, w):
    """y per shot, the rest per row."""
    ll = -np.average(np.where(y[i] == 1, np.log(p), np.log(1 - p)), weights=w)
    print(f"{name:<26} log loss {ll:.4f}  score at", end=" ")
    for s, txt in STEPS:
        near = np.full(len(y), -1)
        for k in np.argsort(-left):
            if left[k] >= s - 0.1:
                near[i[k]] = k
        ok = near >= 0
        print(f"{txt}s {auc(p[near[ok]], y[ok]):.3f}", end="  ")
    print()
    return ll


def locks(p, y, i, lo, hi):
    """First row of each shot past a bar: (called in, right, row)."""
    out = []
    for n in np.unique(i):
        k = np.where(i == n)[0]
        c = k[(p[k] >= hi) | (p[k] <= lo)]
        if len(c):
            up = p[c[0]] >= hi
            out.append((up, up == (y[n] == 1), c[0]))
    return out


def bars(p, y, i, sure, fewest=10):
    """The loosest OUT and IN bars that were right at least `sure` of the time on
    games left out. A side that never gets there is never called."""
    lo, hi = -1.0, 2.0
    for s in np.arange(0.97, 0.5, -0.01):
        for side in ("OUT", "IN"):
            L = locks(p, y, i, 1 - s, 2.0) if side == "OUT" else locks(p, y, i, -1.0, s)
            good = len(L) >= fewest and np.mean([k[1] for k in L]) >= sure
            if good and side == "OUT":
                lo = round(1 - s, 2)
            elif good:
                hi = round(s, 2)
    return lo, hi


def forced(p, y, i, flown, left):
    """IN or OUT on every shot from the first reading at or after each moment."""
    rows = [np.where(i == n)[0] for n in range(len(y))]
    print("in or out on every shot (always OUT is right %.0f%%):" % (100 * (1 - y.mean())))
    for a in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8):
        k = np.array([r[flown[r] >= a][0] if (flown[r] >= a).any() else r[-1] for r in rows])
        c = p[k] >= 0.5
        print(f"  {a:.1f}s after release: right {np.mean(c == (y == 1)):.1%}, IN {np.sum(y[c] == 1)}/{c.sum()}, "
              f"OUT {np.sum(y[~c] == 0)}/{(~c).sum()}, read {np.median(flown[k]):.2f}s after release")
    for a in (0.5, 0.3, 0.1):
        k = np.array([r[left[r] <= a][0] if (left[r] <= a).any() else r[-1] for r in rows])
        c = p[k] >= 0.5
        print(f"  {a:.1f}s before the rim: right {np.mean(c == (y == 1)):.1%}, IN {np.sum(y[c] == 1)}/{c.sum()}, "
              f"OUT {np.sum(y[~c] == 0)}/{(~c).sum()}")


def told(L, shots, left):
    a = lambda up: [ok for u, ok, _ in L if u == up]
    txt = " | ".join(f"{n} {sum(v)}/{len(v)} {np.mean(v) if v else 0:.0%}" for n, v in (("IN", a(True)), ("OUT", a(False))))
    return (f"calls {len(L) / shots:.0%} of shots, right {np.mean([k[1] for k in L]):.0%} | {txt} | "
            f"{np.median([left[k[2]] for k in L]):.2f}s before the rim") if L else "no calls"


if __name__ == "__main__":
    torch.manual_seed(0)
    film = [r for f in sorted(glob.glob(str(ROOT / "data/tracked/part*.pkl"))) for r in pickle.load(open(f, "rb"))]
    real = [r for f in ("train", "test", "more") if (ROOT / f"data/shots_{f}.pkl").exists()
            for r in pickle.load(open(ROOT / f"data/shots_{f}.pkl", "rb")) if usable(r)]
    Xf, jf, lf, wf = table(film)
    yf = np.array([r["make"] for r in film], float)
    X, i, left, w = table(real)
    y, g = np.array([r["make"] for r in real], float), np.array([r["game"] for r in real])
    mean, sd = X.mean(0), X.std(0) + 1e-6
    Z, Zf = np.clip((X - mean) / sd, -5, 5), np.clip((Xf - mean) / sd, -5, 5)
    print(len(film), "tracked threes,", len(real), "broadcast threes from", len(set(g)), "games,", f"{y.mean():.3f} made")
    base = fit(Nets(X.shape[1]).to(DEV), Zf, yf[jf], wf, 4000, 3e-3, 1e-2)
    state = {k: v.clone() for k, v in base.state_dict().items()}
    report("tracked threes only", run(base, Z), y, i, left, w)
    print("  ", end="")
    old, new, tuned = np.zeros(len(X)), np.zeros(len(X)), np.zeros(len(X))
    games = np.unique(g)
    np.random.default_rng(0).shuffle(games)
    folds = [games[k::12] for k in range(12)] if len(games) > 16 else [[k] for k in games]
    for out in folds:
        te = np.isin(g[i], out)
        a, b, m, s = M.fit(X[~te], y[i][~te], w[~te], 30)
        old[te] = 1 / (1 + np.exp(-(b + (X[te] - m) / s @ a)))
        n = fit(Nets(X.shape[1]).to(DEV), Z[~te], y[i][~te], w[~te], 400, 3e-3, 0.3)
        new[te] = run(n, Z[te])
        n = Nets(X.shape[1]).to(DEV)
        n.load_state_dict(state)
        fit(n, Z[~te], y[i][~te], w[~te], 400, 1e-3, 0.0, anchor=0.02)
        tuned[te] = run(n, Z[te])
    print("scored on games left out:")
    print("always the make rate       log loss", round(-(y.mean() * np.log(y.mean()) + (1 - y.mean()) * np.log(1 - y.mean())), 4))
    report("straight-line model", old, y, i, left, w)
    report("network, clips only", new, y, i, left, w)
    report("tracked, then clips", tuned, y, i, left, w)
    flown = np.concatenate([[q["flown"] for q in r["rows"]] for r in real])
    forced(tuned, y, i, flown, left)
    levels = {}
    for sure in (70, 80, 90):
        levels[str(sure)] = bars(tuned, y, i, sure / 100)
        print(f"level {sure}, bars {levels[str(sure)]}:", told(locks(tuned, y, i, *levels[str(sure)]), len(y), left))
    n = Nets(X.shape[1]).to(DEV)
    n.load_state_dict(state)
    fit(n, Z, y[i], w, 400, 1e-3, 0.0, anchor=0.02)
    cpu = lambda v: v.detach().cpu().numpy()
    model = M.Model([(cpu(a), cpu(b)) for a, b in zip(n.w, n.b)], mean, sd, levels)
    model.save()
    a, b = run(n, Z[:50]), [M.Model.load()(q) for r in real for q in r["rows"]][:50]
    print("saved, numpy and torch differ by at most", np.abs(a - b).max())
    np.savez(ROOT / "data/call_scores.npz", p=tuned, old=old, y=y, i=i, left=left, g=g, flown=flown)
