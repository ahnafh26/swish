"""Score the frozen model on games it has never seen.

    python scripts/cache_vision.py test 40
    python scripts/replay.py test
    python scripts/blind_test.py            -> docs/blind_test.csv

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
    model = M.Model.load()
    lo, hi = model.bar
    res = pickle.load(open(ROOT / "data/shots_test.pkl", "rb"))
    table, S = [], []
    for r in res:
        if not r.get("rows"):
            table.append(dict(clip=r["path"], title=r["title"], made=r["make"], release="NOT FOUND"))
            continue
        p = np.array([model(q) for q in r["rows"]])
        left = np.array([q["left"] for q in r["rows"]])
        k = np.where((p >= hi) | (p <= lo))[0]
        call = lambda v: "IN" if v >= hi else "OUT" if v <= lo else "TOO CLOSE"
        s = dict(y=r["make"], p=p, left=left, first=call(p[0]), lock=call(p[k[0]]) if len(k) else None,
                 lock_left=left[k[0]] if len(k) else None, wait=r["rows"][0]["flown"],
                 seen=r["seen_made"])
        S.append(s)
        table.append(dict(clip=r["path"], title=r["title"], made=r["make"], release=s["first"],
                          release_p=round(p[0], 3), locked=s["lock"] or "",
                          seconds_before_rim="" if s["lock"] is None else round(s["lock_left"], 2),
                          last_p=round(p[-1], 3)))
    truth = lambda s: "IN" if s["y"] else "OUT"
    n = len(S)
    print(f"{len(res)} clips, shot found in {n}, make rate of those {np.mean([s['y'] for s in S]):.3f}")
    print(f"release confirmed {np.median([s['wait'] for s in S]):.2f}s after it happened (median)\n")
    out = [show("always say miss", [not s["y"] for s in S], n),
           show("side picked at release, forced", [(s["p"][0] > .5) == s["y"] for s in S], n),
           show("side picked at the rim, forced", [(s["p"][-1] > .5) == s["y"] for s in S], n)]
    c = [s for s in S if s["first"] != "TOO CLOSE"]
    out.append(show("IN / OUT called at release", [s["first"] == truth(s) for s in c], n))
    c = [s for s in S if s["lock"]]
    out.append(show("IN / OUT called before the rim", [s["lock"] == truth(s) for s in c], n))
    for side in ("IN", "OUT"):
        out.append(show(f"   of those, {side}", [s["lock"] == truth(s) for s in c if s["lock"] == side], n))
    if c:
        print(f"   called {np.median([s['lock_left'] for s in c]):.2f}s before the rim (median)")
    print(f"\nranking score (AUC, 0.5 is a coin flip): at release {auc([s['p'][0] for s in S], [s['y'] for s in S]):.3f}, "
          f"at the rim {auc([s['p'][-1] for s in S], [s['y'] for s in S]):.3f}")
    c = [s for s in S if s["seen"] is not None]
    out.append(show("result read from the video afterwards", [s["seen"] == bool(s["y"]) for s in c], n))
    (ROOT / "docs").mkdir(exist_ok=True)
    keys = ["clip", "title", "made", "release", "release_p", "locked", "seconds_before_rim", "last_p"]
    with open(ROOT / "docs/blind_test.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    (ROOT / "docs/blind_test.json").write_text(json.dumps(out, indent=1))
