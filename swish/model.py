"""Turns the physics forecast into an honest probability.

The simulator does not know how noisy one camera really is. A small logistic
model, fitted on training games only, maps its output onto real make rates.
"""
import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "models" / "calibration.json"


def features(r):
    """Numbers known at the moment of the call. r is a row of Shot.log."""
    p = np.clip(r["sim"], 0.02, 0.98)
    x, depth = min(abs(r["x"]), 0.5), min(abs(r["depth"]), 0.6)
    close = min(max(1.0 - r["left"] / 1.2, 0.0), 1.0)       # 0 at release, 1 at the rim
    miss = [np.log(p / (1 - p)), x, x * x, depth]
    return np.array(miss + [m * close for m in miss] + [close, (r["angle"] - 48) / 10, r["dist"] - 7.6])


class Model:
    def __init__(self, w, b, mean, sd, bar):
        self.w, self.b = np.asarray(w, float), float(b)
        self.mean, self.sd = np.asarray(mean, float), np.asarray(sd, float)
        self.bar = tuple(bar)

    def __call__(self, row):
        z = self.b + self.w @ ((features(row) - self.mean) / self.sd)
        return 1 / (1 + np.exp(-z))

    def save(self, path=FILE, **info):
        d = dict(w=self.w.tolist(), b=self.b, mean=self.mean.tolist(), sd=self.sd.tolist(),
                 bar=self.bar, **info)
        Path(path).parent.mkdir(exist_ok=True)
        Path(path).write_text(json.dumps(d, indent=1))

    @classmethod
    def load(cls, path=FILE):
        d = json.loads(Path(path).read_text())
        return cls(d["w"], d["b"], d["mean"], d["sd"], d["bar"])


def fit(X, y, weight, l2=3.0):
    """L2 logistic regression by Newton steps. Returns w, b, mean, sd."""
    mean = np.average(X, axis=0, weights=weight)
    sd = np.sqrt(np.average((X - mean) ** 2, axis=0, weights=weight)) + 1e-6
    Z = np.c_[(X - mean) / sd, np.ones(len(X))]
    reg = np.append(np.full(X.shape[1], l2), 1e-6)
    t = np.zeros(Z.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-Z @ t))
        g = Z.T @ (weight * (p - y)) + reg * t
        A = (Z * (weight * p * (1 - p) + 1e-9)[:, None]).T @ Z + np.diag(reg)
        d = np.linalg.solve(A, g)
        t -= d
        if np.abs(d).max() < 1e-7:
            break
    return t[:-1], t[-1], mean, sd
