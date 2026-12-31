"""Fit the probability model on the training games.

Scores are leave-one-game-out: each game is predicted by a model that never saw
it. The IN / OUT bars are picked from those scores too. The test games are not
touched here.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish import model as M  # noqa: E402

SURE = 0.80         # wanted accuracy when a call is locked


def usable(r):
    return "rows" in r and not r["lost"] and r["rows"][-1]["left"] < 0.35


def table(shots):
    X, y, g, i, left = [], [], [], [], []
    for n, r in enumerate(shots):
        for q in r["rows"]:
            X.append(M.features(q)), y.append(r["make"]), g.append(r["game"]), i.append(n), left.append(q["left"])
    i = np.array(i)
    weight = 1 / np.bincount(i)[i]          # every shot counts once
    return np.array(X), np.array(y, float), np.array(g), i, np.array(left), weight


def out_of_game(X, y, g, weight, l2):
    p = np.zeros(len(y))
    for k in np.unique(g):
        tr = g != k
        w, b, m, s = M.fit(X[tr], y[tr], weight[tr], l2)
        p[~tr] = 1 / (1 + np.exp(-(b + (X[~tr] - m) / s @ w)))
    return p


def auc(p, y):
    a, b = p[y == 1], p[y == 0]
    return np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a])


def locks(p, y, i, lo, hi):
    """First time each shot crosses a bar: (right?, row) per locked shot."""
    out = []
    for n in np.unique(i):
        k = np.where(i == n)[0]
        c = k[(p[k] >= hi) | (p[k] <= lo)]
        if len(c):
            out.append(((p[c[0]] >= hi) == (y[c[0]] == 1), c[0]))
    return out


if __name__ == "__main__":
    shots = [r for r in pickle.load(open(ROOT / "data/shots_train.pkl", "rb")) if usable(r)]
    X, y, g, i, left, weight = table(shots)
    per = np.array([r["make"] for r in shots])
    print(len(shots), "shots, make rate", per.mean().round(3))
    best = min(((np.average(-np.where(y == 1, np.log(p), np.log(1 - p)), weights=weight), l2, p)
                for l2 in (1, 3, 10, 30, 100) for p in [out_of_game(X, y, g, weight, l2)]), key=lambda t: t[0])
    _, l2, p = best
    print("l2", l2, "log loss", round(best[0], 3), "| always guessing the make rate",
          round(-(per.mean() * np.log(per.mean()) + (1 - per.mean()) * np.log(1 - per.mean())), 3))
    for a, b in ((1.4, 1.0), (1.0, 0.7), (0.7, 0.4), (0.4, 0.2), (0.2, 0.0)):
        k = []
        for n in np.unique(i):
            j = np.where((i == n) & (left <= a) & (left >= b))[0]
            if len(j):
                k.append(j[-1])
        print(f"  {b:.1f}s before the rim: n {len(k)}  auc {auc(p[k], y[k]):.3f}  "
              f"right {((p[k] > .5) == y[k]).mean():.3f}  simulator alone "
              f"{auc(X[k, 0], y[k]):.3f}")
    # lowest bars that still reach the wanted accuracy on unseen games
    grid = []
    for hi in np.arange(0.55, 0.91, 0.025):
        L = [r for r, c in locks(p, y, i, -1, hi)]
        grid.append((hi, len(L), np.mean(L) if L else 0))
    for name, G in (("IN", grid), ("OUT", [(lo, len(L), np.mean(L) if L else 0) for lo in np.arange(0.45, 0.09, -0.025)
                                           for L in [[r for r, c in locks(p, y, i, lo, 2)]]])):
        print(name, " ".join(f"{a:.2f}:{n}@{r:.2f}" for a, n, r in G))
        ok = [a for a, n, r in G if r >= SURE and n >= 12]
        if name == "IN":
            hi = float(ok[0]) if ok else 0.9
        else:
            lo = float(ok[0]) if ok else 0.1
    L = locks(p, y, i, lo, hi)
    print(f"bars {lo:.3f} / {hi:.3f}: locks {len(L)}/{len(shots)}, right {np.mean([r for r, _ in L]):.3f}, "
          f"median {np.median([left[c] for _, c in L]):.2f}s before the rim")
    w, b, m, s = M.fit(X, y, weight, l2)
    M.Model(w, b, m, s, (lo, hi)).save(shots=len(shots), l2=l2)
