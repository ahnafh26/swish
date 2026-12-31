"""Did it go in? Read from the video once the ball has come down.

This is only used after the shot, to show the result next to the call. It looks
at where the ball comes out and at the net, which flips up on a make.
"""
import json
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent.parent / "models" / "result.json"
WAIT = 0.5          # seconds watched after the ball was last above the rim
BEFORE = 0.25       # and this long before it gets there


def last_up(seen):
    """Last time the ball was above the rim. seen: (t from arrival, hoop box, ball boxes)."""
    T = 0.0
    for t, h, b in seen:
        if h is not None and len(b):
            x, y = _place(h, b)
            if ((y < 0.2) & (np.abs(x) < 1.3) & (b[:, 4] > 0.25)).any():
                T = max(t, -0.1)
    return T


def _place(h, b):
    """Ball centres in hoop boxes: x from the middle, y down from the top."""
    return ((b[:, 0] + b[:, 2]) / 2 - (h[0] + h[2]) / 2) / (h[2] - h[0]), \
           ((b[:, 1] + b[:, 3]) / 2 - h[1]) / (h[3] - h[1])


def features(seen):
    tall = np.array([(t, h[3] - h[1]) for t, h, _ in seen if h is not None])
    if len(tall) < 5:
        return None
    T = last_up(seen)
    still = tall[tall[:, 0] < 0.05, 1]
    still = np.median(still if len(still) > 2 else tall[:, 1])
    n = np.zeros(4)
    for t, h, b in seen:
        if h is None or not len(b) or not T < t <= T + WAIT:
            continue
        b = b[b[:, 4] > 0.12]
        x, y = _place(h, b)
        x = np.abs(x)
        n += [((x < 0.35) & (y > 0.4) & (y < 1.05)).any(), ((x < 0.45) & (y >= 1.05) & (y < 2)).any(),
              ((x > 0.6) & (x < 2.5) & (y < 1.6)).any(), ((x < 0.8) & (y >= 2) & (y < 3.5)).any()]
    after = np.sort(tall[(tall[:, 0] > T) & (tall[:, 0] <= T + WAIT), 1])[:3]
    flip = np.clip(1 - after.mean() / still, -0.1, 0.5) if len(after) == 3 else 0.0
    return np.array([*np.minimum(n, [2, 3, 4, 3]), 10 * flip])


class Result:
    def __init__(self, w, b):
        self.w, self.b = np.asarray(w, float), float(b)

    @classmethod
    def load(cls):
        return cls(**json.loads(FILE.read_text()))

    def __call__(self, seen):
        """True, False, or None when it cannot tell."""
        x = features(seen)
        if x is None:
            return None
        p = 1 / (1 + np.exp(-(self.b + self.w @ x)))
        return True if p > 0.8 else False if p < 0.2 else None
