"""Paired development results, with uncertainty clustered by game."""
import csv
from pathlib import Path
import sys

import numpy as np


def compare(rows):
    games = sorted({r["game"] for r in rows})
    groups = {g:i for i,g in enumerate(games)}
    by_game = np.zeros((len(games), 6), int)
    for r in rows:
        g = groups[r["game"]]
        by_game[g, 0] += 1
        for i, k in enumerate(("first", "lock", "right", "tracks"), 1):
            by_game[g, i] += int(r["new_"+k]) - int(r["old_"+k])
        by_game[g, 5] += (int(r["new_tracks"]) > 0) - (int(r["old_tracks"]) > 0)
    sample = np.random.default_rng(83).integers(len(games), size=(5000, len(games)))
    summed = by_game[sample].sum(axis=1)
    for i, k in enumerate(("first", "lock", "right", "tracks", "any_track"), 1):
        intervals = np.quantile(100*summed[:, i]/summed[:, 0], [.025, .975])
        print(k, "net", by_game[:, i].sum(), "95% per 100 clips", intervals.round(2))


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        print(Path(filename).name)
        with open(filename, newline="") as f:
            compare(list(csv.DictReader(f)))
