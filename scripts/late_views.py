"""Pictures of the last 1.2 s before the call would be locked: a square that follows the
rim, and the whole court. Nothing after the lock is kept, so the result cannot leak in.

    python scripts/late_views.py train more     -> data/late/<clip>.npz
"""
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from replay import ROOT, record
import cv2
import numpy as np
from swish.engine import LAST
from swish.vision import HOOP, H, W, frames

N, SPAN, SIDE = 16, 1.2, 560


def lock_row(x):
    """The row live would lock on, sure or not."""
    return next((q for q in x["rows"] if q["left"] <= LAST), None)


def cut(x):
    out = (ROOT / "data/late" / x["path"]).with_suffix(".npz")
    row = lock_row(x)
    if out.exists() or row is None:
        return out.exists()
    end = x["release"] + row["flown"]
    hoops = []
    for f in record(x["path"]):
        h = f.of(HOOP, 0.3)
        if end - SPAN - 0.2 < f.t <= end + 1e-3 and len(h):
            b = h[h[:, 4].argmax()]
            hoops.append((f.t, (b[0] + b[2]) / 2, b[1], b[2] - b[0]))
    if len(hoops) < 3:
        return False
    hoops = np.array(hoops)
    pics = [(t, i) for t, i in frames(ROOT / "clips/bard" / x["path"], max(end - SPAN - 0.1, 0), end + 1e-3)]
    if not pics:
        return False
    ts, rim, wide, at = np.array([t for t, _ in pics]), [], [], []
    for want in end - np.linspace(SPAN, 0, N):
        t, img = pics[int(np.abs(ts - want).argmin())]
        assert t <= end + 2e-3
        img = img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        _, cx, top, _ = hoops[np.abs(hoops[:, 0] - t).argmin()]
        M = np.float32([[1, 0, SIDE / 2 - cx], [0, 1, 0.6 * SIDE - top]])
        sq = cv2.warpAffine(img, M, (SIDE, SIDE), borderValue=(114, 114, 114))
        if x["side"] == "right":            # every shot comes in from the same side
            sq, img = sq[:, ::-1], img[:, ::-1]
        rim.append(cv2.imencode(".jpg", cv2.resize(sq, (320, 320), interpolation=cv2.INTER_AREA), [1, 92])[1].tobytes())
        wide.append(cv2.imencode(".jpg", cv2.resize(img, (448, 252), interpolation=cv2.INTER_AREA), [1, 90])[1].tobytes())
        at.append(t - end)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, rim=np.array(rim, object), wide=np.array(wide, object), t=at)
    return True


if __name__ == "__main__":
    cv2.setNumThreads(1)
    todo = [x for k in sys.argv[1:] for x in pickle.load(open(ROOT / f"data/shots_{k}.pkl", "rb")) if x.get("rows") and not x.get("lost")]
    t0, good = time.time(), 0
    with ProcessPoolExecutor(5) as ex:
        for n, ok in enumerate(ex.map(cut, todo, chunksize=4), 1):
            good += ok
            if n % 200 == 0:
                print(n, "/", len(todo), good, "ok", round(time.time() - t0), "s", flush=True)
    print("done", good, "of", len(todo), flush=True)
