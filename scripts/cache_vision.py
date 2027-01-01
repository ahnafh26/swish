"""Run the vision stage over clips once and store the result.

    python scripts/cache_vision.py train more           # which splits
    python scripts/cache_vision.py more --part 0/2      # share the work

A clip is left as soon as its three has been seen to go in or out.
"""
import argparse
import csv
import os
import pickle
import random
import sys
import time
from contextlib import closing
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from swish.engine import Engine  # noqa: E402
from swish.result import Result  # noqa: E402
from swish.vision import H, W, Eyes, ahead, frames  # noqa: E402

OUT = ROOT / "data/cache"
THREE, BATCH = 5.9, 8


def every():
    """Rows of all clips, BARD's, the season's and the twos."""
    for name in ("clips/shots.csv", "data/season.csv", "data/twos.csv"):
        if (ROOT / name).exists():
            yield from csv.DictReader(open(ROOT / name, encoding="utf8"))


def look(eyes, path):
    """Frames of one clip, detected in batches."""
    batch = []
    with closing(ahead(frames(path))) as src:
        for t, img in src:
            batch.append((t, img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)))
            if len(batch) == BATCH:
                yield from done(eyes, batch)
                batch = []
    if batch:
        yield from done(eyes, batch)


def done(eyes, batch):
    if eyes.pose:
        for t, img in batch:
            yield eyes.look(img, t, *eyes.see(img))
        return
    for (t, img), boxes in zip(batch, eyes.spot([i for _, i in batch])):
        yield eyes.look(img, t, boxes)


def cache(eyes, path, out, metres=None):
    """metres: from where a two was really taken, so no other shot ends the clip."""
    eyes.reset()
    eng, rec = Engine(result=Result.load(), sims=20, twos=metres is not None), []
    it = (lambda s: s.dist > THREE) if metres is None else (lambda s: abs(s.dist - metres) < 1.5)
    with closing(look(eyes, path)) as fs:
        for f in fs:
            rec.append(f)
            eng.feed(f)
            s = eng.shots[-1] if eng.shots else None
            if s and it(s) and s.seen_made is not None and f.t > s.arrival + 1.5:
                break
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f, protocol=5)
    tmp.replace(out)
    return len(rec)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("splits", nargs="+")
    a.add_argument("--part", default="0/1")
    a.add_argument("--joints", action="store_true", help="everyone's joints too, as call.py does")
    a.add_argument("--sample", type=int, help="only this many clips, drawn at random")
    a = a.parse_args()
    k, n = map(int, a.part.split("/"))
    cv2.setNumThreads(2)
    count, todo, far = {}, [], {}
    for r in every():
        if r["split"] in a.splits:
            count[r["game"]] = count.get(r["game"], 0) + 1
            todo.append((count[r["game"]], r["path"]))
            if r["split"].startswith("twos"):
                far[r["path"]] = np.hypot(float(r["x"]), float(r["y"])) * 0.03048
    todo = [p for _, p in sorted(todo)]      # a few from every game first
    if a.sample:
        todo = random.Random(1).sample(todo, a.sample)
    todo = todo[k::n]
    eyes, t0, frames_done, i = Eyes(joints=a.joints), time.time(), 0, 0
    left = {p for p in todo if not (OUT / p).with_suffix(".pkl").exists()}
    quiet = time.time()
    while left and time.time() - quiet < 1200:      # still downloading: take what is there, in any order
        here = [p for p in todo if p in left and (ROOT / "clips/bard" / p).exists()]
        if not here:
            time.sleep(10)
        for p in here:
            left.discard(p)
            try:
                frames_done += cache(eyes, ROOT / "clips/bard" / p, (OUT / p).with_suffix(".pkl"), far.get(p))
            except Exception as e:
                print("failed", p, repr(e), flush=True)
            i, quiet = i + 1, time.time()
            if i % 20 == 0:
                print(i, "of", len(todo), round(time.time() - t0), "s,", round(frames_done / (time.time() - t0), 1), "frames/s", flush=True)
