"""Fit the "did it go in" check on the training games -> models/result.json."""
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish import model as M, result as R  # noqa: E402
from swish.vision import BALL, HOOP  # noqa: E402


def one(r):
    seen = []
    for f in pickle.load(open((ROOT / "data/cache" / r["path"]).with_suffix(".pkl"), "rb")):
        t = f.t - r["arrival"]
        if -R.BEFORE < t < 1.6:
            h = f.of(HOOP, 0.3)
            seen.append((t, h[h[:, 4].argmax()] if len(h) else None, f.of(BALL)))
    return R.features(seen)


if __name__ == "__main__":
    S = [r for r in pickle.load(open(ROOT / "data/shots_train.pkl", "rb")) if "rows" in r and not r["lost"]]
    with ProcessPoolExecutor(5) as ex:
        X = list(ex.map(one, S, chunksize=8))
    S, X = zip(*[(s, x) for s, x in zip(S, X) if x is not None])
    X, y, g = np.array(X), np.array([s["make"] for s in S], float), np.array([s["game"] for s in S])
    p = np.zeros(len(y))
    for k in np.unique(g):
        t = g != k
        w, b, m, s = M.fit(X[t], y[t], np.ones(t.sum()))
        p[~t] = 1 / (1 + np.exp(-(b + (X[~t] - m) / s @ w)))
    c = (p > 0.8) | (p < 0.2)
    print(f"{len(y)} shots, right {np.mean((p > .5) == y):.3f}; sure on {c.mean():.2f}, right {np.mean((p > .5) == y, where=c):.3f}")
    w, b, m, s = M.fit(X, y, np.ones(len(y)))
    R.FILE.write_text(json.dumps(dict(w=(w / s).tolist(), b=float(b - (w / s) @ m)), indent=1))
