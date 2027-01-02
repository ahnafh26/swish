"""Paired changes per attempt, resampling whole development games."""
import csv
from pathlib import Path

import numpy as np


def intervals(rows, draws=10000):
    games = sorted({r["game"] for r in rows})
    if not games or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Expected unique development clips")
    counts = np.zeros((len(games), 4), dtype=int)
    for r in rows:
        counts[games.index(r["game"])] += [1] + [
            int(r["new_" + k]) - int(r["old_" + k]) for k in ("first", "lock", "right")]
    sample = np.random.default_rng(8).integers(len(games), size=(draws, len(games)))
    totals = counts[sample].sum(axis=1)
    rates = 100 * totals[:, 1:] / totals[:, :1]
    return np.vstack([100 * counts[:, 1:].sum(axis=0) / len(rows),
                      np.quantile(rates, [.025, .975], axis=0)])


if __name__ == "__main__":
    with open(Path(__file__).resolve().parents[1] / "data/hand_full.csv") as f:
        rows = list(csv.DictReader(f))
    print(len(rows), len({r["game"] for r in rows}), "clips and games")
    print("first, locked, correct per attempt (pp), estimate then 95% bounds")
    print(intervals(rows).round(2))
