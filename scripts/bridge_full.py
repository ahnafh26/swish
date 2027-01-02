"""Full development comparison with camera memory, paired by clip."""
import csv
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys

from bridge_release import Bridge, HandOrigin, ROOT
from replay_twos import cached, game


def report(x):
    if x["err"]:
        raise RuntimeError(x["err"])
    calls = x.get("calls", {})
    lock = calls.get("lock")
    return dict(match=int("calls" in x), first=int("release" in calls), lock=int(bool(lock)),
                right=int(bool(lock and (lock["call"] == "IN") == bool(x["make"]))),
                tracks=len(x["tracks"]), release=x.get("release"), dist=x.get("dist"))


def replay(rows):
    return {x["path"]: report(x) for x in game(rows, HandOrigin if "--hand" in sys.argv else Bridge)}


if __name__ == "__main__":
    with open(ROOT / "data/shots_twos.pkl", "rb") as f:
        old = {x["path"]: x for x in pickle.load(f)}
    batches = cached("twos")
    if set(old) != {x["path"] for rows in batches.values() for x in rows}:
        raise ValueError("Incomplete development cache")
    with ProcessPoolExecutor(6) as pool:
        new = {k:v for batch in pool.map(replay, batches.values()) for k,v in batch.items()}
    rows = []
    for path, x in old.items():
        rows.append(dict(path=path, game=x["game"], kind=x["kind"], metres=x["metres"],
                         **{"old_"+k:v for k,v in report(x).items()},
                         **{"new_"+k:v for k,v in new[path].items()}))
    name = "hand" if "--hand" in sys.argv else "bridge"
    with open(ROOT / f"data/{name}_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for k in ("match", "first", "lock", "right", "tracks"):
        a, b = ([x[prefix+k] for x in rows] for prefix in ("old_", "new_"))
        print(k, sum(a), sum(b), "gains", sum(y>x for x,y in zip(a,b)),
              "losses", sum(x>y for x,y in zip(a,b)))
