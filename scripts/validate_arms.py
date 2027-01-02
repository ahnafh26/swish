"""Validate recognition changes on complete development games in event order."""
from concurrent.futures import ProcessPoolExecutor
import csv
import pickle

from raised_arms import ROOT, RaisedArms
from replay_twos import cached, game
from coverage_now import game as threes


def score_twos(rows):
    return [dict(path=x["path"], tracks=len(x["tracks"]), calls=x.get("calls", {}), err=x["err"])
            for x in game(rows, RaisedArms)]


def score_threes(rows):
    return threes(rows, RaisedArms)


def totals(label, rows):
    print(label, "attempts, tracks, first, locks, right", len(rows), sum(r[4] for r in rows),
          sum(bool(r[5]) for r in rows), sum(bool(r[6]) for r in rows),
          sum(bool(r[6]) and (r[6]=="IN")==bool(int(r[1])) for r in rows), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for split in ("blind", "season", "twos"):
            if split == "twos":
                with open(ROOT / "data/shots_twos.pkl", "rb") as f:
                    original = pickle.load(f)
                labels = {x["path"]: x["make"] for x in original}
                candidate = [x for batch in pool.map(score_twos, cached(split).values()) for x in batch]
                def convert(x):
                    assert not x["err"]
                    return [x["path"], labels[x["path"]], "", "",
                            x["tracks"] if isinstance(x["tracks"], int) else len(x["tracks"]),
                            *(x.get("calls", {}).get(k, {}).get("call", "") for k in ("release","lock"))]
                before, after = [list(map(convert, xs)) for xs in (original, candidate)]
            else:
                with open(ROOT / f"data/shots_{split}.pkl", "rb") as f:
                    games = {}
                    for x in pickle.load(f):
                        games.setdefault(x["game"], []).append(x)
                batches = [sorted(v, key=lambda x:int(x["path"].split("/")[1][:-4])) for v in games.values()]
                after = [r for batch in pool.map(score_threes, batches) for r in batch]
                before = [r for batch in pool.map(threes, batches) for r in batch]
            assert sorted(x[0] for x in before)==sorted(x[0] for x in after)
            totals(split+" original", before)
            totals(split+" raised", after)
            with open(ROOT / f"out/raised_{split}.csv", "w", newline="") as f:
                csv.writer(f).writerows(after)
