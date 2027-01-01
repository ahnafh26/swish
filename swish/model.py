"""Turns the physics forecast into an honest probability.

The simulator does not know how noisy one camera really is. A few small networks,
trained on tracked NBA threes and then on broadcast clips (scripts/train_call.py),
map its output onto real make rates.
"""
import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "models" / "call.npz"
TWOS = FILE.with_name("call_twos.npz")      # the same for shots from inside three range


def features(r):
    """Numbers known at the moment of the call. r is a row of Shot.log.

    x runs along the court, which the camera sees well, depth runs away from it,
    which it does not. off says how much of the shot's own direction is depth.
    """
    p = np.clip(r["sim"], 0.02, 0.98)
    x, d = np.clip(r["x"], -0.8, 0.8), np.clip(r["depth"], -0.8, 0.8)
    al, ac = np.clip(r["along"], -0.9, 0.9), np.clip(r["across"], -0.4, 0.4)
    left = min(max(r["left"], 0.0), 1.4)
    # the same x read from the last few pictures alone, see engine.glance
    none = r["gx"] is None
    g = x if none else np.clip(r["gx"], -0.8, 0.8)
    gap, late = np.clip(g - x, -0.4, 0.4), 0.0 if none else np.clip(r["gt"], -0.2, 0.2)
    return np.array([np.log(p / (1 - p)), x, abs(x), d, abs(d), al, abs(al), ac, abs(ac), np.hypot(x, d),
                     r["off"], abs(r["off"]), min(r["sd_along"], 0.5), min(r["sd_across"], 0.3), left, left * left,
                     (r["angle"] - 47) / 8, r["dist"] - 7.6, min(r["rms"], 3.0), min(r["n"], 40) / 20,
                     g, abs(g), gap, abs(gap), late, abs(late)])


class Model:
    """A few small networks averaged. layers: [(w, b), ...], one slice per network."""

    def __init__(self, layers, mean, sd, bars):
        self.layers = [(np.asarray(w, float), np.asarray(b, float)) for w, b in layers]
        self.mean, self.sd = np.asarray(mean, float), np.asarray(sd, float)
        self.bars = {k: tuple(v) for k, v in bars.items()}      # name: (OUT below, IN above)

    def __call__(self, row):
        x = np.clip((features(row) - self.mean) / self.sd, -5, 5)[None, None]
        for k, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if k < len(self.layers) - 1:
                x = np.tanh(x)
        return float(1 / (1 + np.exp(-x.mean())))

    def save(self, path=FILE):
        d = {f"{n}{k}": v.astype("f4") for k, wb in enumerate(self.layers) for n, v in zip("wb", wb)}
        np.savez_compressed(path, mean=self.mean, sd=self.sd, bars=json.dumps(self.bars), **d)

    @classmethod
    def load(cls, path=FILE):
        d = np.load(path)
        n = sum(k.startswith("w") for k in d.files)
        return cls([(d[f"w{k}"], d[f"b{k}"]) for k in range(n)], d["mean"], d["sd"], json.loads(str(d["bars"])))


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
