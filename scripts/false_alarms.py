"""Does it cry wolf? Plays with no three in them: turnovers, steals and fouls,
free throws, and two-pointers. From training games.

    python scripts/false_alarms.py get
    python scripts/false_alarms.py 0/2      # one part, -> data/calm0.pkl
    python scripts/false_alarms.py show
"""
import ast
import collections
import csv
import pickle
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from games import split  # noqa: E402
from get_clips import get  # noqa: E402

EACH, THREE = 80, 6.7       # clips of a kind, metres


def kind(acts):
    a = {x["action"] for x in acts}
    if a <= {"Turnover", "Steal", "Foul"}:
        return "no shot"
    return "free throw" if a == {"Free Throw"} else "two" if a == {"2PT Shot"} and len(acts) == 1 else None


def plays():
    pool = collections.defaultdict(list)
    for p in csv.DictReader(open(ROOT / "data/bard/dataset_paths.csv", encoding="utf8"), delimiter=";"):
        k = kind(ast.literal_eval(p["actions"]))
        if k and split(p["urls"].split("/")[0]) == "train":
            pool[k].append(p["urls"])
    return [(k, p) for k in sorted(pool) for p in random.Random(0).sample(pool[k], EACH)]


def watch(eyes, eng, path):
    from swish.vision import ahead, frames
    eyes.reset()
    eng.clear()
    eng.shots, eng.hints, last = [], [], 0
    for t, img in ahead(frames(path)):
        eng.feed(eyes.look(img, t))
        last = t
    return dict(seconds=last, alerts=[(h["t"], h["dist"]) for h in eng.hints],
                shots=[(s.release, s.dist, s.lost, s.arrival, s.log[-1]["t"], s.seen_made,
                        {k: c["call"] for k, c in s.calls.items()}) for s in eng.shots])


if __name__ == "__main__":
    if sys.argv[1] == "get":
        with ThreadPoolExecutor(2) as ex:
            list(ex.map(get, [p for _, p in plays()]))
    elif sys.argv[1] == "show":
        R = [r for f in sorted((ROOT / "data").glob("calm*.pkl")) for r in pickle.load(open(f, "rb"))]
        for k in ("no shot", "free throw", "two"):
            S = [r for r in R if r["kind"] == k]
            m = sum(r["seconds"] for r in S) / 60
            shots = [s for r in S for s in r["shots"]]
            three = [s for s in shots if s[1] > THREE and not s[2]]
            print(f"{k:<11}{len(S)} clips, {m:.0f} min: {sum(len(r['alerts']) for r in S)} alerts, {len(shots)} shots followed, "
                  f"{len(three)} taken for threes, {sum('lock' in s[6] for s in three)} of those called IN or OUT")
            for r in S:
                for s in r["shots"]:
                    if s[1] > THREE and not s[2] and k != "two":
                        print("    ", r["path"], f"{s[0]:.1f}s {s[1] / 0.3048:.0f} ft", s[6].get("lock"), "went", s[5])
    else:
        from swish.engine import Engine
        from swish.vision import Eyes
        k, n = map(int, sys.argv[1].split("/"))
        eyes, eng, out = Eyes(joints=True), Engine.load(), []
        for name, p in plays()[k::n]:
            out.append(dict(kind=name, path=p, **watch(eyes, eng, ROOT / "clips/bard" / p)))
        pickle.dump(out, open(ROOT / f"data/calm{k}.pkl", "wb"))
