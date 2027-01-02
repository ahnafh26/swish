"""Would a long flight distinguish mislocated jumpers from finishes? Development only."""
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def assess(clips, duration):
    chosen = []
    for x in clips:
        if x.get("calls") != {} or x["dist"] >= 2:
            continue
        for row in x["rows"]:
            if row["left"] < .15:
                break
            if row["flown"] >= .20 and row["left"] + row["flown"] >= duration:
                chosen.append((x, row))
                break
    return (len(chosen), sum(x["metres"] >= 3 for x, _ in chosen),
            sum((r["p"] >= .5) == bool(x["make"]) for x, r in chosen))


if __name__ == "__main__":
    with open(ROOT / "data/shots_twos.pkl", "rb") as f:
        clips = pickle.load(f)
    print("minimum flight, candidates, labelled >=3m, right")
    for t in (.6, .7, .8, .9, 1.0):
        print(t, *assess(clips, t))
