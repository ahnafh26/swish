"""Queue non-attempt calls for independent review. Metadata is not visual ground truth."""
import ast
from collections import Counter
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bucket(actions):
    names = {x["action"] for x in actions}
    if not names or not names <= {"Turnover", "Steal", "Foul"}:
        raise ValueError(names)
    return "foul" if "Foul" in names else "turnover_or_steal"


if __name__ == "__main__":
    with open(ROOT / "data/negative_bridge.csv") as f:
        results = {x["clip"]:x for x in csv.DictReader(f)}
    with open(ROOT / "data/bard/dataset_paths.csv", encoding="utf8") as f:
        groups = {x["urls"]:bucket(ast.literal_eval(x["actions"]))
                  for x in csv.DictReader(f, delimiter=";") if x["urls"] in results}
    if set(groups) != set(results):
        raise ValueError("Missing event labels")
    counts = Counter()
    with open(ROOT / "out/negative_review.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip", "group", "locks", "visual_action", "whistle", "notes"])
        for path, row in results.items():
            group = groups[path]
            counts[group, "clips"] += 1
            counts[group, "locks"] += int(row["hand"])
            if int(row["hand"]):
                counts[group, "flagged"] += 1
                w.writerow([path, group, row["hand"], "", "", ""])
    print(counts)
