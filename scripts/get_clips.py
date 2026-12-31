"""Download three-point clips from BARD (CC BY 4.0) and write clips/shots.csv.

    python scripts/get_clips.py train more      # everything but the blind games
    python scripts/get_clips.py blind           # only once the model is frozen
"""
import concurrent.futures as cf
import csv
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from games import split, threes

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://huggingface.co/datasets/GabrieleGiudici/BARD/resolve/main/"


def get(path):
    out = ROOT / "clips/bard" / path
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    for wait in (2, 10, 40, None):
        try:
            urllib.request.urlretrieve(BASE + path, tmp)
            tmp.replace(out)
            return
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def main(splits):
    rows, order = [], []
    for game, pool in threes().items():
        random.Random(0).shuffle(pool)
        for i, (path, shot, url) in enumerate(pool):
            title = urllib.parse.parse_qs(urllib.parse.urlparse(url).query).get("title", [""])[0]
            rows.append(dict(split=split(game), game=game, path=path, make=int(shot["result"]),
                             number=shot["player"], color=shot["color"], title=title))
            if split(game) in splits:
                order.append((i, path))
    (ROOT / "clips").mkdir(exist_ok=True)
    with open(ROOT / "clips/shots.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    order.sort()            # a few from every game first
    failed = 0
    with cf.ThreadPoolExecutor(6) as ex:
        jobs = [ex.submit(get, p) for _, p in order]
        for n, j in enumerate(jobs, 1):
            failed += j.exception() is not None
            if n % 100 == 0:
                print(n, "/", len(jobs), "failed", failed, flush=True)
    print("done,", failed, "failed")


if __name__ == "__main__":
    main(sys.argv[1:])
