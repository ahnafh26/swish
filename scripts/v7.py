"""Replay cached observations in time order with the shipped model."""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swish.engine import Engine, Shot, THREE
from swish.model import Model


def evaluate(name):
    model = Model.load()
    engines = [Engine(bar=model.bars["80"], selective=v) for v in (False, True)]
    with open(ROOT / "data" / f"shots_{name}.pkl", "rb") as f:
        shots = pickle.load(f)
    results = []
    for x in shots:
        if not x.get("rows") or x["dist"] < THREE:
            continue
        pair = [Shot(0, 0, x["side"], x["dist"], None, None) for _ in engines]
        for row in x["rows"]:
            r = dict(row, p=float(model(row)))
            for e, s in zip(engines, pair):
                s.log.append(r)
                e._call(s, r)
            if all(s.passed or "lock" in s.calls for s in pair):
                break
        results.append((bool(x["make"]), *(s.calls.get("lock") for s in pair)))
    return results


def report(name, rows):
    print(name, len(rows), "eligible")
    for k, label in enumerate(("standard", "V7"), 1):
        calls = [(r[0], r[k]) for r in rows if r[k]]
        print(label, "coverage", round(len(calls)/len(rows), 3))
        for side in (None, "IN", "OUT"):
            sub = [(y, c) for y, c in calls if not side or c["call"] == side]
            if sub:
                correct = sum(y == (c["call"] == "IN") for y, c in sub)
                print(side or "all", correct, "/", len(sub), round(correct/len(sub), 3),
                      "median estimated lead", round(np.median([c["left"] for y, c in sub]), 3))


if __name__ == "__main__":
    combined = []
    for name in ("blind", "season"):
        rows = evaluate(name)
        report(name, rows)
        combined.extend(rows)
    report("combined", combined)
