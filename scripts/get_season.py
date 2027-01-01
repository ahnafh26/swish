"""Threes of the 2025-26 Celtics season and the 2026 Knicks playoffs: open clips of
every shot, matched to the public shot records, in data/season.csv.

    python scripts/get_season.py season       # everything but the third blind set
    python scripts/get_season.py blind3       # only once the model is frozen
"""
import concurrent.futures as cf
import csv
import io
import json
import random
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HUB = "https://huggingface.co/"
SETS = {"bos": "koppolusameer/celtics_2025_2026_all_fga_videos",
        "nyk": "koppolusameer/knicks_2026_nbafinals_shots"}
SHOTS = "https://github.com/shufinskiy/nba_data/raw/main/datasets/shotdetail{}_2025.tar.xz"
# the third blind test, drawn before any clip of either set was downloaded
BLIND = {"bos": 12, "nyk": 4}


def records():
    out = {}
    for part in ("", "_po"):
        raw = urllib.request.urlopen(SHOTS.format(part)).read()
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            f = tar.extractfile(next(m for m in tar if m.name.endswith(".csv")))
            for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf8")):
                out[int(r["GAME_ID"]), int(r["GAME_EVENT_ID"])] = r
    return out


def table():
    shots, rows = records(), []
    for team, name in SETS.items():
        files = json.load(urllib.request.urlopen(HUB + "api/datasets/" + name))["siblings"]
        files = sorted(f["rfilename"] for f in files if f["rfilename"].endswith(".mp4"))
        ids = {f: tuple(int(v) for v in Path(f).stem.split("_")[:2]) for f in files}
        blind = random.Random(2027).sample(sorted({g for g, _ in ids.values()}), BLIND[team])
        for f in files:
            r = shots.get(ids[f])
            if r and r["SHOT_TYPE"].startswith("3"):
                g = f"{team}-{ids[f][0]}"
                rows.append(dict(split="blind3" if ids[f][0] in blind else "season", game=g, path=f"{g}/{ids[f][1]}.mp4",
                                 make=int(r["SHOT_MADE_FLAG"]), player=r["PLAYER_NAME"], feet=int(r["SHOT_DISTANCE"]),
                                 x=int(r["LOC_X"]), y=int(r["LOC_Y"]), kind=r["ACTION_TYPE"], title=r["PLAYER_NAME"] + " " + r["ACTION_TYPE"],
                                 url=f"{HUB}datasets/{name}/resolve/main/{f}"))
    return rows


def get(r):
    out = ROOT / "clips/bard" / r["path"]
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    for wait in (2, 10, 40, None):
        try:
            urllib.request.urlretrieve(r["url"], tmp)
            tmp.replace(out)
            return
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


if __name__ == "__main__":
    rows = table()
    with open(ROOT / "data/season.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for k in ("season", "blind3"):
        q = [r for r in rows if r["split"] == k]
        print(k, len({r["game"] for r in q}), "games", len(q), "threes")
    print("blind3:", *sorted({r["game"] for r in rows if r["split"] == "blind3"}))
    todo = [r for r in rows if r["split"] in sys.argv[1:]]
    random.Random(0).shuffle(todo)
    failed = 0
    with cf.ThreadPoolExecutor(3) as ex:
        jobs = [ex.submit(get, r) for r in todo]
        for n, j in enumerate(jobs, 1):
            failed += j.exception() is not None
            if n % 100 == 0:
                print(n, "/", len(jobs), "failed", failed, flush=True)
    print("done,", failed, "failed")
