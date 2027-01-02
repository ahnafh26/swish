"""Delay only uncertain reads, charging for any lost locks. Development games only."""
from pathlib import Path

import numpy as np


def evaluate(data, margin, deadline):
    p, i, t, y = (data[k] for k in ("p", "i", "left", "y"))
    eligible = (t > 0) & ((p <= .25) | (t <= deadline) | ((t <= .30) & (abs(p - .5) >= margin)))
    ids = np.flatnonzero(eligible)
    idx = ids[np.unique(i[ids], return_index=True)[1]]
    hit = np.zeros(len(y), dtype=int)
    hit[i[idx]] = (p[idx] >= .5) == y[i[idx]]
    return hit, len(idx), np.median(t[idx])


if __name__ == "__main__":
    data = np.load(Path(__file__).resolve().parents[1] / "data/call_scores.npz", allow_pickle=True)
    base = evaluate(data, 0, .30)[0]
    games, group = np.unique(data["g"], return_inverse=True)
    samples = np.random.default_rng(7).integers(len(games), size=(5000, len(games)))
    for margin, deadline in [(0, .3), (.05, .2), (.10, .2), (.10, .15), (.15, .15)]:
        hit, count, lead = evaluate(data, margin, deadline)
        diff = np.bincount(group, weights=hit-base)
        gain = diff[samples].sum(1) / np.bincount(group)[samples].sum(1)
        print(margin, deadline, hit.sum(), "/", count, "median lead", round(lead, 3),
              "change per attempt (pp), 95% game bootstrap", np.round(np.quantile(gain, [.025, .975])*100, 2))
