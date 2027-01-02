"""Replay identical observations across detectors on local negative development clips."""
import csv
import pickle

from bridge_release import Bridge, Engine, HandOrigin, ROOT
from cache_vision import look
from swish.vision import Eyes


def paths():
    return sorted({x["path"] for f in (ROOT / "data").glob("calm*.pkl")
                   for x in pickle.load(open(f, "rb")) if x["kind"] == "no shot"})


def replay(eyes, path):
    engines = [cls.load(twos=True) for cls in (Engine, Bridge, HandOrigin)]
    eyes.reset()
    last = None
    for frame in look(eyes, ROOT / "clips/bard" / path):
        for e in engines:
            e.feed(frame)
        last = frame.t
    if not last:
        raise RuntimeError(path)
    return [path, last, *[sum("lock" in s.calls for s in e.shots) for e in engines]]


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(2)
    clips = paths()
    eyes = Eyes(joints=True)
    with open(ROOT / "data/negative_bridge.csv", "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip", "seconds", "original", "bridge", "hand"])
        for i, path in enumerate(clips, 1):
            writer.writerow(replay(eyes, path))
            f.flush()
            if i % 5 == 0:
                print(i, "of", len(clips), flush=True)
