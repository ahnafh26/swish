"""Does the picture before the lock know more than the flight path alone?

    python scripts/late_probe.py            # features on the graphics card, then scores

Whole games are left out. The flight model's own chances are also from games it had not seen.
"""
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from late_views import ROOT, lock_row
from train_call import usable
from v2_data import folds, report
from v2_features import net, prepare
from v2_probe import scored

FEATS = ROOT / "data/feats"


def shots():
    """Every shot the flight model was scored on, with its chance at the lock."""
    d = np.load(ROOT / "data/call_scores.npz")
    real = [x for k in ("train", "test", "more") if (ROOT / f"data/shots_{k}.pkl").exists()
            for x in pickle.load(open(ROOT / f"data/shots_{k}.pkl", "rb")) if usable(x)]
    assert len(real) == len(d["y"]) and all(int(x["make"]) == y for x, y in zip(real, d["y"]))
    at = np.searchsorted(d["i"], np.arange(len(real)))
    out = []
    for n, x in enumerate(real):
        row = lock_row(x)
        f = (ROOT / "data/late" / x["path"]).with_suffix(".npz")
        if row is not None and f.exists():
            out.append(dict(path=x["path"], game=x["game"], make=int(x["make"]), file=f,
                            p=float(d["p"][at[n] + next(k for k, q in enumerate(x["rows"]) if q is row)])))
    return out


def read(f, view):
    z = np.load(f, allow_pickle=True)[view]
    return np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR_RGB) for b in z])


def features(rs, name, view):
    out = FEATS / f"{name}_{view}_late.npz"
    old = dict(zip(*(np.load(out)[k] for k in ("path", "x")))) if out.exists() else {}
    new, t0 = [r for r in rs if r["path"] not in old], time.time()
    if new:
        m, size = net(name)
        m = m.cuda().eval().half()
        with ThreadPoolExecutor(4) as ex, torch.inference_mode():
            for i in range(0, len(new), 8):
                x = np.stack(list(ex.map(lambda r: read(r["file"], view), new[i:i + 8])))
                old.update(zip([r["path"] for r in new[i:i + 8]], m(prepare(torch.from_numpy(x).cuda(), size).half()).float().cpu().numpy()))
        np.savez(out, path=np.array(list(old)), x=np.stack(list(old.values())))
        print(name, view, len(new), "new,", round(time.time() - t0), "s", flush=True)
    return np.stack([old[r["path"]] for r in rs])


if __name__ == "__main__":
    rs = shots()
    y, g = np.array([r["make"] for r in rs], float), [r["game"] for r in rs]
    p = np.clip([r["p"] for r in rs], 1e-3, 1 - 1e-3)
    flight, f = np.log(p / (1 - p))[:, None], folds(g)
    report("flight path, as it is now", p, y, f)
    report("flight path, refitted", scored(None, y, g, flight), y, f)
    both = []
    for name in ("r2p1", "mvit"):
        for view in ("rim", "wide"):
            x = features(rs, name, view)
            both.append(x)
            report(f"{name} {view} alone", scored(x, y, g), y, f)
            report(f"{name} {view} and the flight path", scored(x, y, g, flight), y, f)
    report("all views and the flight path", scored(np.hstack(both), y, g, flight), y, f)
