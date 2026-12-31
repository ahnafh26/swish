"""Replay cached clips through the caller and save every shot with its result.

    python scripts/replay.py train        -> data/shots_train.pkl
"""
import csv
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"      # one process per core instead, much faster
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish.engine import Engine  # noqa: E402
from swish.release import Release  # noqa: E402
from swish.result import Result  # noqa: E402

THREE = 5.9     # metres; feet closer than this are not the labelled three


def e_view(s):
    return s.fit.C, s.fit.roll


def record(path):
    """The stored frames of a clip, with joints where cache_pose.py found them."""
    f = (ROOT / "data/cache" / path).with_suffix(".pkl")
    fs = pickle.load(open(f, "rb"))
    g = (ROOT / "data/pose" / path).with_suffix(".npz")
    if g.exists():
        d = np.load(g)
        rows = np.concatenate([d["box"], d["kp"].reshape(-1, 51)], 1)
        at = {round(t, 3): i for i, t in enumerate(d["t"])}
        for x in fs:
            i = at.get(round(x.t, 3))
            x.people = None if i is None else rows[d["frame"] == i]
    return fs


def one(r):
    e = Engine(result=Result.load(), spot=Release.load())       # the chance comes later, train_call.py
    err = None
    try:
        for fr in record(r["path"]):
            e.feed(fr)
    except Exception as x:      # keep going, but count it
        err = repr(x)
    found = [s for s in e.shots if s.dist > THREE]
    s = found[-1] if found else None
    out = dict(path=r["path"], game=r["game"], make=int(r["make"]), title=r["title"], err=err,
               n_shots=len(e.shots), hints=[h['t'] for h in e.hints], n_threes=len(found))
    if s:
        out.update(release=s.release, hint=s.hint, seen=s.seen, dist=s.dist, u=(s.fit.axes[0]).tolist(), side=s.side, arrival=s.arrival,
                   seen_made=s.seen_made, lost=s.lost, track=s.track, body=s.body, frames=[g['t'] for g in s.entries], C=e_view(s), p_ref=s.fit.p_ref, shift=s.shift, rows=[x for x in s.log if "stale" not in x])
    return out


def cached(split):
    rows = [r for r in csv.DictReader(open(ROOT / "clips/shots.csv", encoding="utf8")) if r["split"] == split]
    return [r for r in rows if (ROOT / "data/cache" / r["path"]).with_suffix(".pkl").exists()]


if __name__ == "__main__":
    split = sys.argv[1]
    rows, t0 = cached(split), time.time()
    with ProcessPoolExecutor(6) as ex:
        res = list(ex.map(one, rows, chunksize=2))
    pickle.dump(res, open(ROOT / f"data/shots_{split}{sys.argv[2] if len(sys.argv) > 2 else ''}.pkl", "wb"))
    ok = [r for r in res if "rows" in r]
    print(f"{len(res)} clips, {len(ok)} with a three found, {sum(r['err'] is not None for r in res)} errors, "
          f"{sum(r['n_threes'] > 1 for r in res)} with extra threes, {time.time() - t0:.0f}s")
    for e in {r["err"] for r in res if r["err"]}:
        print("  ", e)
