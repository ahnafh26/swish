"""Score the frozen model on games it has never seen.

    python scripts/cache_vision.py blind --joints
    python scripts/replay.py blind
    python scripts/blind_test.py            -> docs/blind_test_2.csv

Every labelled clip counts: a shot the program did not find is listed as such.
"""
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish import model as M  # noqa: E402
from swish.engine import LAST  # noqa: E402


def wilson(k, n, z=1.96):
    if not n:
        return 0.0, 1.0
    p = k / n
    c, h = (p + z * z / 2 / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (c - h) / (1 + z * z / n), (c + h) / (1 + z * z / n)


def show(name, right, total):
    k, n = int(np.sum(right)), len(right)
    lo, hi = wilson(k, n)
    print(f"{name:<42}{k:>4}/{n:<4} {100 * k / max(n, 1):5.1f}%  "
          f"(95% range {100 * lo:.0f}-{100 * hi:.0f}%)  of {total} shots")
    return dict(name=name, right=k, called=n, shots=total)


def auc(p, y):
    p, y = np.array(p), np.array(y)
    a, b = p[y == 1], p[y == 0]
    return float(np.mean([(x > b).mean() + 0.5 * (x == b).mean() for x in a]))


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "blind"
    model = M.Model.load()
    res = pickle.load(open(ROOT / f"data/shots_{split}.pkl", "rb"))
    word = lambda v: "IN" if v >= 0.5 else "OUT"
    table, S = [], []
    for r in res:
        if not r.get("rows"):
            table.append(dict(clip=r["path"], title=r["title"], made=r["make"], first_read="NOT FOUND"))
            continue
        p = np.array([model(q) for q in r["rows"]])
        left = np.array([q["left"] for q in r["rows"]])
        flown = np.array([q["flown"] for q in r["rows"]])
        s = dict(y=r["make"], p=p, left=left, flown=flown, seen=r["seen_made"], hint=r.get("hint"),
                 wait=r["seen"] - r["release"])
        for name, (lo, hi) in model.bars.items():       # the engine's rule, see Engine._call
            k = np.where((p >= hi) | (p <= lo) | (left <= LAST))[0]
            k = k[0] if len(k) else len(p) - 1
            s[name] = dict(call=word(p[k]), left=left[k], after=flown[k], sure=bool(p[k] >= hi or p[k] <= lo))
        S.append(s)
        c = s["80"]
        table.append(dict(clip=r["path"], title=r["title"], made=r["make"], first_read=word(p[0]),
                          first_p=round(p[0], 3), first_after_release=round(flown[0], 2), locked=c["call"],
                          locked_before_rim=round(c["left"], 2), right="yes" if (c["call"] == "IN") == r["make"] else "NO",
                          last_p=round(p[-1], 3)))
    truth = lambda s: "IN" if s["y"] else "OUT"
    n = len(S)
    print(f"{len(res)} clips, shot found in {n}, make rate of those {np.mean([s['y'] for s in S]):.3f}")
    h = [s["hint"]["t"] is not None for s in S if s["hint"]]
    print(f"hands seen letting go on {len(h)} of {n}; flight confirmed {np.median([s['wait'] for s in S]):.2f}s after release (median)\n")
    out = [show("always say OUT", [not s["y"] for s in S], n),
           show("first read, IN or OUT", [word(s["p"][0]) == truth(s) for s in S], n)]
    print(f"   read {np.median([s['flown'][0] for s in S]):.2f}s after release (median)")
    for a in (0.1, 0.2, 0.4, 0.6):
        at = lambda s: s["p"][np.argmax(s["flown"] >= a)] if (s["flown"] >= a).any() else s["p"][-1]
        out.append(show(f"IN or OUT {a}s after release", [word(at(s)) == truth(s) for s in S], n))
    for name in model.bars:
        out.append(show(f"locked call, level {name}", [s[name]["call"] == truth(s) for s in S], n))
        for side in ("IN", "OUT"):
            out.append(show(f"   of those, {side}", [s[name]["call"] == truth(s) for s in S if s[name]["call"] == side], n))
        print(f"   locked {np.median([s[name]['left'] for s in S]):.2f}s before the rim (median)")
        out.append(show(f"   only the sure ones, level {name}", [s[name]["call"] == truth(s) for s in S if s[name]["sure"]], n))
    out.append(show("IN or OUT at the rim", [word(s["p"][-1]) == truth(s) for s in S], n))
    print(f"\nranking score (AUC, 0.5 is a coin flip): first read {auc([s['p'][0] for s in S], [s['y'] for s in S]):.3f}, "
          f"at the rim {auc([s['p'][-1] for s in S], [s['y'] for s in S]):.3f}")
    c = [s for s in S if s["seen"] is not None]
    out.append(show("result read from the video afterwards", [s["seen"] == bool(s["y"]) for s in c], n))
    (ROOT / "docs").mkdir(exist_ok=True)
    keys = ["clip", "title", "made", "first_read", "first_p", "first_after_release", "locked", "locked_before_rim", "right", "last_p"]
    tag = "_2" if split == "blind" else "_" + split     # the first blind test keeps its files
    with open(ROOT / f"docs/blind_test{tag}.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    (ROOT / f"docs/blind_test{tag}.json").write_text(json.dumps(out, indent=1))
