"""Teach the chance of going in on twos, starting from the model of threes.

    python scripts/train_twos.py            # score on games left out
    python scripts/train_twos.py save       # then fit on everything -> models/call_twos.npz

Scores are on whole games the model has not seen. The twos_blind games are not touched.
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("SWISH_DEV", "cpu")       # small networks, one fold per core is quickest
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from train_call import DEV, ROOT, Nets, auc, bars, fit, run, table
from swish import model as M
from swish.engine import Engine, Shot

OUT = M.TWOS
FOLDS = 10


def start(m):
    """The networks of a saved model, ready to go on learning."""
    n = Nets(len(m.mean)).to(DEV)
    with torch.no_grad():
        for p, (w, b) in zip(zip(n.w, n.b), m.layers):
            p[0].copy_(torch.tensor(w))
            p[1].copy_(torch.tensor(b))
    return n


def locked(shots, i, p, bar):
    """The call each shot would be locked with live: (made, call, seconds left)."""
    e, out = Engine(bar=bar, twos=True), []
    for k, x in enumerate(shots):
        s = Shot(0, 0, x["side"], x["dist"], None, None)
        for row, q in zip(x["rows"], p[i == k]):
            e._call(s, dict(row, p=float(q)))
        c = s.calls.get("lock")
        if c:
            out.append((bool(x["make"]), c["call"] == "IN", c["left"], c["sure"]))
    return np.array(out, float)


def tell(name, shots, i, p, bar, y):
    c = locked(shots, i, p, bar)
    hit = c[:, 0] == c[:, 1]
    last = np.array([p[i == k][-1] for k in range(len(shots))])
    up, sure = c[:, 1] == 1, c[:, 3] == 1
    print(f"{name:<22} locked {len(c)}/{len(shots)}, right {hit.mean():.1%} +-{np.sqrt(hit.mean() * (1 - hit.mean()) / len(hit)):.1%} "
          f"(always OUT {1 - y.mean():.1%}), IN {hit[up].sum()}/{up.sum()}, OUT {hit[~up].sum()}/{(~up).sum()}, "
          f"sure {hit[sure].sum()}/{sure.sum()}, {np.median(c[:, 2]):.2f}s before the rim, auc at the end {auc(last, y):.3f}")


def fold(job):
    Z, y, w, te, steps, anchor = job
    torch.set_num_threads(1)
    torch.manual_seed(0)
    return run(fit(start(M.Model.load()), Z[~te], y[~te], w[~te], steps, 1e-3, 0.0, anchor=anchor), Z[te])


if __name__ == "__main__":
    torch.manual_seed(0)
    shots = [x for x in pickle.load(open(ROOT / "data/shots_twos.pkl", "rb")) if x.get("rows") and not x["lost"]]
    X, i, left, w = table(shots)
    y, g = np.array([x["make"] for x in shots], float), np.array([x["game"] for x in shots])
    old = M.Model.load()
    Z = np.clip((X - old.mean) / old.sd, -5, 5).astype("f4")
    was = run(start(old), Z)
    print(len(shots), "twos from", len(set(g)), "games,", f"{y.mean():.3f} made")
    tell("model of threes", shots, i, was, old.bars["80"], y)
    games = np.unique(g)
    np.random.default_rng(0).shuffle(games)
    best, pool = {}, ProcessPoolExecutor(int(os.environ.get("SWISH_FOLD_WORKERS", "4")))
    for name, steps, anchor in (("held on tightly", 300, 0.1), ("held on", 400, 0.02), ("held on loosely", 600, 0.004)):
        p = np.zeros(len(X), "f4")
        test = [np.isin(g[i], games[k::FOLDS]) for k in range(FOLDS)]
        for te, q in zip(test, pool.map(fold, [(Z, y[i], w, te, steps, anchor) for te in test])):
            p[te] = q
        best[name] = p
        np.savez_compressed(ROOT / ("data/twos_" + name.replace(" ", "_") + ".npz"),
                            p=p, was=was, i=i, paths=[x["path"] for x in shots])
        level = {str(s): bars(p, y, i, s / 100) for s in (70, 80, 90)}
        tell(name, shots, i, p, level["80"], y)
        print("   bars", level)
        if name == "held on":
            keep = level
    p = best["held on"]
    d = np.array([x["metres"] for x in shots])
    for lo, hi in ((0, 2.5), (2.5, 4), (4, 5.5), (5.5, 9)):
        k = np.where((d >= lo) & (d < hi))[0]
        if len(k) > 20:
            j = np.isin(i, k)
            tell(f"  from {lo}-{hi} m", [shots[q] for q in k], np.searchsorted(k, i[j]), p[j], keep["80"], y[k])
    if "save" in sys.argv:
        n = fit(start(old), Z, y[i], w, 400, 1e-3, 0.0, anchor=0.02)
        cpu = lambda v: v.detach().cpu().numpy()
        M.Model([(cpu(a), cpu(b)) for a, b in zip(n.w, n.b)], old.mean, old.sd, keep).save(OUT)
        print("saved", OUT)
