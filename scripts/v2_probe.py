"""Do the views say anything about the result? Straight-line models on the video
features, each game scored by a model that never saw it.

    python scripts/v2_probe.py --net mvit --cut release
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_data import CUTS, ROOT, VIEWS, folds, report, rows  # noqa: E402


def fit(x, y, l2):
    """Ridge logistic regression on the graphics card's big brother, the processor."""
    x, y = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    w = torch.zeros(x.shape[1] + 1, dtype=torch.float64)
    x1 = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)
    pen = torch.full((x1.shape[1],), float(l2), dtype=torch.float64)
    pen[-1] = 1e-6
    for _ in range(12):
        p = torch.sigmoid(x1 @ w)
        h = (x1 * (p * (1 - p)).clamp_min(1e-6)[:, None]).T @ x1 + torch.diag(pen)
        step = torch.linalg.solve(h, x1.T @ (p - y) + pen * w)
        w = w - step
        if step.abs().max() < 1e-6:
            break
    return lambda q: torch.sigmoid(torch.cat([torch.as_tensor(q, dtype=torch.float64), torch.ones(len(q), 1, dtype=torch.float64)], 1) @ w).numpy()


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


def squeeze(a, b, dim=64):
    """Scale and keep the main directions, learned from a alone."""
    m, s = a.mean(0), a.std(0) + 1e-6
    a, b = (a - m) / s, (b - m) / s
    if a.shape[1] <= dim:
        return a, b
    _, _, v = torch.pca_lowrank(torch.as_tensor(a), q=dim, niter=4)
    v = v.numpy()
    a, b = a @ v, b @ v
    s = a.std(0) + 1e-6
    return a / s, b / s


def scored(x, y, games, small=None, l2s=(30, 300, 3000, 30000)):
    """Chance of every shot from a model that never saw its game. How much to hold the
    model back is chosen inside the training games."""
    out, f = np.zeros(len(y)), folds(games)
    for k in range(5):
        a, b = f != k, f == k
        g = folds(np.array(games)[a], 4, seed=1)
        best = []
        ax, bx = (np.zeros((a.sum(), 0)), np.zeros((b.sum(), 0))) if x is None else squeeze(x[a], x[b])
        if small is not None:
            m, s = small[a].mean(0), small[a].std(0) + 1e-6
            ax, bx = np.hstack([ax, 5 * (small[a] - m) / s]), np.hstack([bx, 5 * (small[b] - m) / s])   # held back less
        for l2 in l2s:
            best.append(np.mean([loss(fit(ax[g != j], y[a][g != j], l2)(ax[g == j]), y[a][g == j]) for j in range(4)]))
        out[b] = fit(ax, y[a], l2s[int(np.argmin(best))])(bx)
    return out


def habits(rs, y, f_games):
    """For each shot, how often its shooter hits, from the other games only."""
    f, out = folds(f_games), np.full(len(rs), np.nan)
    who = np.array([r["player"] or "" for r in rs])
    for k in range(5):
        a = f != k
        base = y[a].mean()
        for p in set(who[~a]) - {""}:
            q = a & (who == p)
            out[(~a) & (who == p)] = (y[q].sum() + 60 * base) / (q.sum() + 60)
    return out


def own(x, rs, games):
    """Features as the difference from the shooter's usual ones in other games (20+ shots)."""
    f, who, out = folds(games), np.array([r["player"] or "" for r in rs]), np.full_like(x, np.nan)
    for k in range(5):
        for p in set(who) - {""}:
            usual = (f != k) & (who == p)
            if usual.sum() >= 20:
                out[(f == k) & (who == p)] = x[(f == k) & (who == p)] - x[usual].mean(0)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--net", default="mvit")
    a.add_argument("--cut", default="release", choices=CUTS)
    a = a.parse_args()
    rs = {r["path"]: r for r in rows()}
    xs = {}
    for v in VIEWS:
        f = ROOT / f"data/feats/{a.net}_{v}_{a.cut}.npz"
        if f.exists():
            z = np.load(f)
            xs[v] = dict(zip(z["path"], z["x"]))
    both = [p for p in rs if all(p in x for x in xs.values())]
    rs = [rs[p] for p in both]
    xs = {v: np.stack([x[p] for p in both]).astype(np.float32) for v, x in xs.items()}
    y, games = np.array([r["make"] for r in rs]), np.array([r["game"] for r in rs])
    feet = np.array([[r["feet"], abs(r["feet"] - 24)] for r in rs])
    print(f"\n{a.net}, pictures up to {a.cut}: {len(rs)} threes, {len(set(games))} games")
    report("distance only", scored(None, y, games, feet), y, folds(games))
    for v, x in xs.items():
        report(v, scored(x, y, games), y, folds(games))
    report("all views + distance", scored(np.hstack(list(xs.values())), y, games, feet), y, folds(games))
    known = np.array([r["player"] is not None for r in rs])
    if known.sum() > 500:
        rk, yk, gk = [r for r, q in zip(rs, known) if q], y[known], games[known]
        hit = habits(rk, yk, gk)[:, None]
        hit = np.where(np.isnan(hit), yk.mean(), hit)
        report("shooter's own average + distance", scored(None, yk, gk, np.hstack([hit, feet[known]])), yk, folds(gk))
        for v, x in xs.items():
            d = own(x[known], rk, gk)
            ok = ~np.isnan(d[:, 0])
            report(f"{v}, against the shooter's own form", scored(d[ok], yk[ok], gk[ok]), yk[ok], folds(gk[ok]))
