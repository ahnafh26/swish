"""Report every scheduled attempt. Distance matching is a proxy for shot identity."""
import csv
import pickle
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def classify(x):
    if x is None:
        return "missing_cache"
    if x["err"]:
        return "error"
    if not x["tracks"]:
        return "no_track"
    if "calls" not in x:
        return "wrong_range"
    if "lock" in x["calls"]:
        return "right" if (x["calls"]["lock"]["call"] == "IN") == bool(x["make"]) else "wrong"
    if "release" in x["calls"]:
        return "first_only"
    return "late" if x["late"] else "no_read"


def audit(split):
    with open(ROOT / "data/twos.csv", encoding="utf8") as f:
        planned = [r for r in csv.DictReader(f) if r["split"] == split]
    with open(ROOT / f"data/shots_{split}.pkl", "rb") as f:
        records = pickle.load(f)
    by_path = {x["path"]: x for x in records}
    if len(by_path) != len(records) or not planned:
        raise ValueError("duplicate replay path or empty split")
    stats = Counter()
    with open(ROOT / f"data/{split}_audit.csv", "w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["game", "path", "kind", "made", "status", "tracked", "lost"])
        for row in planned:
            x = by_path.get(row["path"])
            tag = classify(x)
            stats[tag] += 1
            out.writerow([row["game"], row["path"], row["kind"], row["make"], tag,
                          len(x["tracks"]) if x else 0, x.get("lost") if x else None])
    locks = stats["right"] + stats["wrong"]
    print(split, len(planned), dict(stats))
    print("First reads", locks + stats["first_only"], "locks", locks,
          "correct per scheduled attempt", round(stats["right"]/len(planned), 4))


if __name__ == "__main__":
    audit(sys.argv[1])
