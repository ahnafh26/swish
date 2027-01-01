"""Cut three views of every three out of the broadcast, up to 0.13 s after the release:
the hands and the ball, the shooter's whole body, and the wide picture.

    python scripts/cut_views.py train more blind     -> data/views/<clip>.npz
"""
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish.vision import frames  # noqa: E402

BEFORE, AFTER = 1.5, 0.14
HANDS, BODY, WIDE = 128, 160, (288, 162)


def overlap(a, b):
    w = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
    h = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    i = np.clip(w, 0, None) * np.clip(h, 0, None)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i)


def follow(r, z):
    """Box and wrists of the shooter at every moment. Only looks at frames up to the release:
    later ones would let the cut itself lean towards where the ball went."""
    t0, ts, rows = r["release"], z["t"], []
    body = [(t, np.array(b)) for t, b in r["body"] if t <= t0 + 0.01]
    if not body:
        return None
    bt = np.array([t for t, _ in body])
    for i, t in enumerate(ts):
        if t > t0 + 0.01:
            break
        j = np.abs(bt - t).argmin()
        if abs(bt[j] - t) > 0.1:
            continue
        q = z["frame"] == i
        if not q.any():
            continue
        o = overlap(body[j][1], z["box"][q, :4])
        k = o.argmax()
        if o[k] < 0.4:
            continue
        kp, b = z["kp"][q][k], z["box"][q][k, :4]
        w = kp[9:11][kp[9:11, 2] > 0.3, :2]
        rows.append([t, *b, *(w.mean(0) if len(w) else (np.nan, np.nan))])
    return np.array(rows) if len(rows) > 8 else None


def smooth(t, rows, c):
    """A steady value at time t, held still after the last frame."""
    ok = ~np.isnan(rows[:, c])
    if not ok.any():
        return None
    w = np.exp(-0.5 * ((rows[ok, 0] - min(t, rows[-1, 0])) / 0.05) ** 2) + 1e-9
    return (w * rows[ok, c]).sum() / w.sum()


def cut(img, x, y, size, out):
    m = np.float32([[out / size, 0, out / 2 - x * out / size], [0, out / size, out / 2 - y * out / size]])
    return cv2.warpAffine(img, m, (out, out), flags=cv2.INTER_AREA if size > out else cv2.INTER_LINEAR)


def jpg(img):
    return np.frombuffer(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])[1], np.uint8)


def one(r):
    cv2.setNumThreads(1)
    out = (ROOT / "data/views" / r["path"]).with_suffix(".npz")
    if out.exists():
        return 1
    rows = follow(r, np.load((ROOT / "data/pose" / r["path"]).with_suffix(".npz")))
    if rows is None or rows[-1, 0] < r["release"] - 0.15:
        return 0
    near = rows[rows[:, 0] > r["release"] - 0.5]
    tall = np.median(near[:, 4] - near[:, 2])
    t, hands, body, wide = [], [], [], []
    for s, img in frames(ROOT / "clips/bard" / r["path"], max(r["release"] - BEFORE, 0), r["release"] + AFTER):
        x1, y1, x2, y2, wx, wy = (smooth(s, rows, c) for c in range(1, 7))
        if wx is None:
            return 0
        t.append(s - r["release"])
        hands.append(jpg(cut(img, wx, wy, 0.75 * tall, HANDS)))
        body.append(jpg(cut(img, (x1 + x2) / 2, y2 - 0.62 * tall, 1.5 * tall, BODY)))
        wide.append(jpg(cv2.resize(img, WIDE, interpolation=cv2.INTER_AREA)))
    if len(t) < 20:
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    size = [[len(v) for v in q] for q in (hands, body, wide)]
    np.savez(out, t=t, size=size, hands=np.concatenate(hands), body=np.concatenate(body), wide=np.concatenate(wide), tall=tall)
    return 1


if __name__ == "__main__":
    todo = [r for k in sys.argv[1:] for r in pickle.load(open(ROOT / f"data/shots_{k}.pkl", "rb")) if r.get("release") is not None]
    t0, good = time.time(), 0
    with ProcessPoolExecutor(3) as ex:
        for i, ok in enumerate(ex.map(one, todo, chunksize=4), 1):
            good += ok
            if i % 200 == 0:
                print(i, "/", len(todo), good, "cut", round(time.time() - t0), "s", flush=True)
    print("done", good, "of", len(todo))
