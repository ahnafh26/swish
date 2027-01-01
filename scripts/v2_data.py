"""Everything the at-release models learn from: one row per three, its views and its game."""
import csv
import pickle
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIEWS = ("hands", "body", "wide")
CUTS = {"release": 0.001, "50ms": 0.055, "100ms": 0.105}     # last moment a model may see


def rows(season=True, bard=True):
    """Blind set three is never listed here."""
    out = []
    if bard:
        for k in ("train", "more", "blind"):
            for r in pickle.load(open(ROOT / f"data/shots_{k}.pkl", "rb")):
                if r.get("release") is not None:
                    out.append(dict(path=r["path"], game=r["game"], make=r["make"], feet=r["dist"] / 0.3048, src="bard", player=None, shot=r))
    if season and (ROOT / "data/season.csv").exists():
        for r in csv.DictReader(open(ROOT / "data/season.csv", encoding="utf8")):
            if r["split"] == "season":
                out.append(dict(path=r["path"], game=r["game"], make=int(r["make"]), feet=float(np.hypot(int(r["x"]), int(r["y"])) / 10),
                                src=r["game"][:3], player=r["player"], kind=r["kind"], x=int(r["x"]), y=int(r["y"])))
    return [r for r in out if file(r).exists()]


def file(r, kind="views"):
    return (ROOT / "data" / kind / r["path"]).with_suffix(".npz")


def clip(z, view, cut=0.001, n=16, span=1.0):
    """n pictures of one view, evenly over the last `span` seconds before the cut. uint8 RGB."""
    i = VIEWS.index(view)
    t, size = z["t"], z["size"][i]
    end = np.cumsum(size)
    ok = np.flatnonzero(t <= cut)
    want = t[ok[-1]] - np.linspace(span, 0, n)
    pick = ok[np.abs(t[ok][None] - want[:, None]).argmin(1)]
    raw, seen = z[view], {}
    for j in pick:
        if j not in seen:
            seen[j] = cv2.imdecode(raw[end[j] - size[j]:end[j]], cv2.IMREAD_COLOR_RGB)
    return np.stack([seen[j] for j in pick])


def folds(games, k=5, seed=0):
    """Fold number of every row, whole games together."""
    names = sorted(set(games))
    order = np.random.default_rng(seed).permutation(len(names))
    at = {names[g]: i % k for i, g in enumerate(order)}
    return np.array([at[g] for g in games])


def auc(p, y):
    r = np.empty(len(p))
    r[np.argsort(p, kind="stable")] = np.arange(1, len(p) + 1)
    for v in np.unique(p):              # ties share a rank
        q = p == v
        if q.sum() > 1:
            r[q] = r[q].mean()
    n = y.sum()
    return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def report(name, p, y, fold=None):
    """Right at p >= 0.5, against always saying the commoner side; ranking score with its error.
    Ranked inside each fold: a model with nothing to say just repeats the average of its
    training games, which is high exactly when the left out games were low, and mixing
    the folds turns that into a score below 0.5."""
    fold = np.zeros(len(y), int) if fold is None else fold
    parts = []
    for k in np.unique(fold):
        q = fold == k
        a, n1, n0 = auc(p[q], y[q]), y[q].sum(), (1 - y[q]).sum()
        v = (a * (1 - a) + (n1 - 1) * (a / (2 - a) - a * a) + (n0 - 1) * (2 * a * a / (1 + a) - a * a)) / (n1 * n0)
        parts.append((a, v))
    a, v = np.array(parts).T
    w = (1 / v) / (1 / v).sum()
    a, se = (w * a).sum(), np.sqrt(1 / (1 / v).sum())
    right, base = ((p >= 0.5) == (y == 1)).mean(), max(y.mean(), 1 - y.mean())
    print(f"{name:<38} auc {a:.3f} +-{se:.3f}   right {100 * right:.1f}%  (always the same side {100 * base:.1f}%)  n={len(y)}", flush=True)
    return a, right
