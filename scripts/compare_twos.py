"""Compare the prespecified anchored candidate to production at identical thresholds."""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swish.engine import Engine, Shot, THREE
from swish.model import Model


def compare(suffix=""):
    print("candidate", "held_on" + suffix)
    old = Model.load()
    e = Engine(bar=old.bars["80"], twos=True)
    with open(ROOT / "data/shots_twos.pkl", "rb") as f:
        clips = pickle.load(f)
    data = np.load(ROOT / f"data/twos_held_on{suffix}.npz")
    by_path = {x["path"]: x for x in clips}
    p, was, idx = data["p"], data["was"], data["i"]
    counts = {}
    for j, path in enumerate(data["paths"]):
        x = by_path[path]
        rows = x["rows"]
        start, stop = idx.searchsorted([j, j+1])
        assert stop-start == len(rows)
        game = counts.setdefault(x["game"], np.zeros((2, 3), int))
        for k, scores in enumerate((was, p if x["dist"] < THREE else was)):
            shot = Shot(0, 0, x["side"], x["dist"], None, None)
            for row, prob in zip(rows, scores[start:stop]):
                e._call(shot, dict(row, p=float(prob)))
                if "lock" in shot.calls:
                    break
            call = shot.calls.get("lock")
            game[k, 0] += 1
            if call:
                game[k, 1] += 1
                game[k, 2] += int((call["call"] == "IN") == bool(x["make"]))
    games = np.array(list(counts.values()))
    sample = np.random.default_rng(89).integers(len(games), size=(5000, len(games)))
    boot = games[sample].sum(1)
    delta = (boot[:, 1, 2] - boot[:, 0, 2]) / boot[:, 0, 0]
    print("eligible, locks, correct (current then candidate)", games.sum(0).tolist())
    print("change in correct calls per eligible attempt, game bootstrap 95%", np.quantile(delta, [.025, .975]))
    print("excluded development attempts", len(clips)-len(data["paths"]))


if __name__ == "__main__":
    compare()
    if '--explore' in sys.argv:
        compare('_loosely')
        compare('_tightly')
