"""Find the joints of everyone in the picture from 1.8 s before to 0.4 s after
each release. Uses the shots found by replay.py, and takes the whole clip where
none was found, so the next replay can find it with the joints.

    python scripts/cache_pose.py train more     -> data/pose/<clip>.npz
"""
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish.nets import Net, load, unpad  # noqa: E402
from swish.vision import frames  # noqa: E402

BEFORE, AFTER = 1.8, 0.4
AHEAD = 2           # clips held in memory while the graphics card works


def read(r):
    t0 = r.get("release")
    if t0 is None:
        f = list(frames(ROOT / "clips/bard" / r["path"]))
        return np.array([t for t, _ in f]), [i for _, i in f]
    f = list(frames(ROOT / "clips/bard" / r["path"], max(t0 - BEFORE, 0), t0 + AFTER))
    return np.array([t for t, _ in f]), [i for _, i in f]


if __name__ == "__main__":
    pose = Net(ROOT / "models/pose.pt", conf=0.15)
    out = lambda r: (ROOT / "data/pose" / r["path"]).with_suffix(".npz")
    todo = [r for k in sys.argv[1:] for r in pickle.load(open(ROOT / f"data/shots_{k}.pkl", "rb"))]
    todo = [r for r in todo if not out(r).exists()]
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        jobs = [ex.submit(read, r) for r in todo[:AHEAD]]
        for i, r in enumerate(todo):
            ts, im = jobs[i].result()
            jobs[i] = None
            if i + AHEAD < len(todo):
                jobs.append(ex.submit(read, todo[i + AHEAD]))
            res = [unpad(q) for a in range(0, len(im), 8) for q in pose(load(im[a:a + 8]))]
            q = np.concatenate(res)
            out(r).parent.mkdir(parents=True, exist_ok=True)
            np.savez(out(r), t=ts, frame=np.repeat(np.arange(len(res)), [len(k) for k in res]),
                     box=q[:, :5], kp=q[:, 6:].reshape(-1, 17, 3))
            if i % 40 == 39:
                print(i + 1, "/", len(todo), round(time.time() - t0), "s", flush=True)
