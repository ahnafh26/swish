"""Run the vision stage over a list of clips once and store the result.

    python scripts/cache_vision.py train 40      # split, max clips per game
"""
import collections
import csv
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish.vision import Eyes, ahead, frames  # noqa: E402

OUT = ROOT / "data/cache"


def cache(eyes, path, out):
    if out.exists():
        return
    eyes.reset()
    rec = [eyes.look(img, t) for t, img in ahead(frames(path))]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f, protocol=5)
    tmp.replace(out)


if __name__ == "__main__":
    split, cap = sys.argv[1], int(sys.argv[2])
    rows = [r for r in csv.DictReader(open(ROOT / "clips/shots.csv", encoding="utf8")) if r["split"] == split]
    n = collections.Counter()
    todo = []
    for r in rows:
        n[r["game"]] += 1
        if n[r["game"]] <= cap:
            todo.append((n[r["game"]], r["path"]))
    todo.sort()          # one clip per game at a time, so a partial run is balanced
    eyes, t0 = Eyes(), time.time()
    for i, (_, p) in enumerate(todo):
        cache(eyes, ROOT / "clips/bard" / p, (OUT / p).with_suffix(".pkl"))
        if i % 10 == 9:
            print(i + 1, "/", len(todo), round(time.time() - t0), "s", flush=True)
