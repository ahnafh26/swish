"""Collect locked turnover trajectories for development-only pass diagnostics."""
import csv
import pickle

from negative_bridge import Engine, ROOT, Eyes, look, paths


def collect():
    import cv2
    cv2.setNumThreads(2)
    allowed = set(paths())
    eyes = Eyes(joints=True)
    results = []
    with open(ROOT / "out/negative_review.csv") as f:
        for row in csv.DictReader(f):
            if row["group"] != "turnover_or_steal":
                continue
            path = row["clip"]
            if path not in allowed:
                raise ValueError(path)
            engine = Engine.load(twos=True)
            eyes.reset()
            for frame in look(eyes, ROOT / "clips/bard" / path):
                engine.feed(frame)
            locked = [s for s in engine.shots if "lock" in s.calls]
            if len(locked) != int(row["locks"]):
                raise RuntimeError(path)
            for s in locked:
                print(path, s.release, flush=True)
                results.append(dict(path=path, release=s.release, calls=s.calls,
                                    rows=[r for r in s.log if "stale" not in r]))
    return results


if __name__ == "__main__":
    records = collect()
    with open(ROOT / "data/turnover_details.pkl", "xb") as f:
        pickle.dump(records, f)
