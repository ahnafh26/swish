"""Twos that are jump shots, floaters or hooks, from the same open clips as
get_season.py. Layups, dunks and tips are left out. Writes data/twos.csv.

    python scripts/get_twos.py twos          # to learn from
    python scripts/get_twos.py twos_blind    # only once the model is frozen
"""
import concurrent.futures as cf
import csv
import json
import random
import sys
import urllib.request
from pathlib import Path

from get_season import HUB, ROOT, SETS, get, records

NEAR = ("layup", "dunk", "tip", "finger")
TEST = 20       # games kept for the blind test, drawn before any clip was downloaded


def table():
    shots, rows = records(), []
    with open(ROOT / "data/season.csv", encoding="utf8") as f:
        closed = {r["game"] for r in csv.DictReader(f) if r["split"] == "blind3"}
    for team, name in SETS.items():
        files = json.load(urllib.request.urlopen(HUB + "api/datasets/" + name))["siblings"]
        for f in sorted(f["rfilename"] for f in files if f["rfilename"].endswith(".mp4")):
            game, event = (int(v) for v in Path(f).stem.split("_")[:2])
            r, g = shots.get((game, event)), f"{team}-{game}"
            if not r or g in closed or not r["SHOT_TYPE"].startswith("2"):
                continue
            if any(w in r["ACTION_TYPE"].lower() for w in NEAR):
                continue
            rows.append(dict(split="twos", game=g, path=f"{g}/{event}.mp4", make=int(r["SHOT_MADE_FLAG"]),
                             player=r["PLAYER_NAME"], feet=int(r["SHOT_DISTANCE"]), x=int(r["LOC_X"]), y=int(r["LOC_Y"]),
                             kind=r["ACTION_TYPE"], title=r["PLAYER_NAME"] + " " + r["ACTION_TYPE"],
                             url=f"{HUB}datasets/{name}/resolve/main/{f}"))
    test = random.Random(2028).sample(sorted({r["game"] for r in rows}), TEST)
    for r in rows:
        if r["game"] in test:
            r["split"] = "twos_blind"
    return rows


if __name__ == "__main__":
    out = ROOT / "data/twos.csv"
    if out.exists():        # the draw stays as it was
        rows = list(csv.DictReader(open(out, encoding="utf8")))
    else:
        rows = table()
        with open(out, "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for k in ("twos", "twos_blind"):
        q = [r for r in rows if r["split"] == k]
        print(k, len({r["game"] for r in q}), "games", len(q), "shots", sum(int(r["make"]) for r in q), "made")
    print("blind:", *sorted({r["game"] for r in rows if r["split"] == "twos_blind"}), flush=True)
    todo = [r for r in rows if r["split"] in sys.argv[1:]]
    random.Random(0).shuffle(todo)
    failed = 0
    with cf.ThreadPoolExecutor(4) as ex:
        for n, j in enumerate([ex.submit(get, r) for r in todo], 1):
            failed += j.exception() is not None
            if n % 50 == 0:
                print(n, "/", len(todo), "failed", failed, flush=True)
    print("done,", failed, "failed")
