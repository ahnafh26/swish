"""Recheck clips excluded by the old three-point range filter."""
from replay import ROOT, record, Engine, pickle, ProcessPoolExecutor
import csv
import sys


def inspect_clip(x):
    engine = Engine.load(twos=True)
    if "--long" in sys.argv:
        engine.back_times += (0.5, 0.6)
    for frame in record(x["path"]):
        engine.feed(frame)
    return [(x["path"], round(s.release, 2), round(s.dist, 2), x["make"],
             s.calls.get("release", {}).get("call"), s.calls.get("lock", {}).get("call"),
             s.seen_made) for s in engine.shots] or [(x["path"], None, None, x["make"], None, None, None)]


if __name__ == "__main__":
    clips = []
    for split in ("blind", "season"):
        with open(ROOT / f"data/shots_{split}.pkl", "rb") as f:
            clips.extend(x for x in pickle.load(f) if not x.get("rows"))
    name = "recovery_long" if "--long" in sys.argv else "recovery"
    with ProcessPoolExecutor(4) as pool, open(ROOT / f"out/{name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "release", "metres", "label", "first", "lock", "net"])
        for rows in pool.map(inspect_clip, clips):
            writer.writerows(rows)
            f.flush()
