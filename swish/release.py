"""Spots the moment the ball leaves the hand, from the ball and everyone's wrists.

While a player holds the ball it sits about 0.09 body heights from the wrist. One
frame after the release that is 0.19, two frames after 0.29. A small model on the
last few frames turns this into the chance that a shot was just let go.
"""
from collections import deque
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "models" / "release.npz"
KEEP = 0.4      # seconds of history


class Release:
    def __init__(self, w=None, b=0.0, mean=0.0, sd=1.0, bar=0.8):
        self.w, self.b, self.mean, self.sd, self.bar = w, float(b), mean, sd, float(bar)
        self.clear()

    @classmethod
    def load(cls, path=FILE):
        return cls(**{k: v for k, v in np.load(path).items()})

    def clear(self):
        self.h = deque()
        self.owner = None           # box of the player nearest to the ball

    def push(self, t, ball, shift, people):
        """One frame. Returns the chance of a release, or None if it cannot tell."""
        if ball is None or people is None or not len(people):
            return None
        tall = people[:, 3] - people[:, 1]
        k = people[:, 5:].reshape(len(people), 17, 3)
        w = k[:, 9:11]
        d = np.where(w[:, :, 2] > 0.3, np.hypot(w[:, :, 0] - ball[0], w[:, :, 1] - ball[1]), 1e4).min(1) / tall
        j = int(d.argmin())
        shoulder = k[j, 5:7, 1].mean()
        self.h.append((t, min(d[j], 1.5), (shoulder - ball[1]) / tall[j], (shoulder - w[j, :, 1].min()) / tall[j],
                       *(ball[:2] - shift), tall[j]))
        if d[j] < 0.2:
            self.owner = people[j, :4]
        while t - self.h[0][0] > KEEP:
            self.h.popleft()
        if len(self.h) < 4:
            return None
        x = features(np.array(self.h))
        if self.w is None:
            return x
        return float(1 / (1 + np.exp(-np.clip(self.b + (x - self.mean) / self.sd @ self.w, -30, 30))))


def features(h):
    """h: rows of time, wrist gap, ball and hand above the shoulder, ball x, y, height."""
    t, d, up, hand, x, y, tall = h.T
    i = len(h) - 1
    back = lambda dt: max(int(np.searchsorted(t, t[i] - dt + 0.005)) - 1, 0)
    a, b, c = back(0.034), back(0.067), back(0.117)
    v = lambda j, q: (q[i] - q[j]) / tall[i] / max(t[i] - t[j], 0.016)
    near = d[:i].min()
    f = np.array([d[i], d[i] - d[a], d[a] - d[b], d[b] - d[c], near, min(d[a], 0.6), up[i], hand[i],
                  -v(a, y), -v(c, y), abs(v(a, x)), abs(v(c, x)), hand[:i].max(), up[:i].max()])
    f = np.clip(np.nan_to_num(f), -6, 6)
    was = near < 0.13
    return np.concatenate([f, f * f, f * f[0], f * f[4], f * f[8], f * f[9],
                           [(f[0] > 0.15) * was * (f[8] > 0.5), (f[0] > 0.2) * was * (f[9] > 1)]])
