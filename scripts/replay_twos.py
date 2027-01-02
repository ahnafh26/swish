"""Replay the cached twos through the caller, game by game in the order they were
played, so the camera found in one clip helps the next one as it does live.

    python scripts/replay_twos.py twos       -> data/shots_twos.pkl
"""
import csv
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from replay import ROOT, Engine, record      # first, it keeps numpy to one core a process
import numpy as np
from swish.engine import SPOTS

NEAR = 2.5          # metres between the track and the shot record to be the same shot, floaters read far


def cached(split):
    """{game: rows in playing order} of the clips that have been through the detectors."""
    games = {}
    for r in csv.DictReader(open(ROOT / "data/twos.csv", encoding="utf8")):
        if r["split"] == split and (ROOT / "data/cache" / r["path"]).with_suffix(".pkl").exists():
            games.setdefault(r["game"], []).append(r)
    return {g: sorted(v, key=lambda r: int(r["path"].split("/")[1][:-4])) for g, v in games.items()}


def game(rows, engine_cls=Engine):
    spots, out = [], []
    for r in rows:
        e = engine_cls.load(twos=True)
        e.spots.extend(spots)
        x = dict(path=r["path"], game=r["game"], make=int(r["make"]), kind=r["kind"], player=r["player"],
                 metres=float(np.hypot(float(r["x"]), float(r["y"]))) * 0.03048, err=None)
        try:
            for f in record(r["path"]):
                e.feed(f)
        except Exception as err:
            x["err"] = repr(err)
        spots = list(e.spots)[-SPOTS:]
        x["tracks"] = [dict(release=s.release, dist=s.dist, lost=s.lost, calls=s.calls, seen_made=s.seen_made) for s in e.shots]
        # the shot is the track from the right place, the last one if there are more
        near = [s for s in e.shots if abs(s.dist - x["metres"]) < NEAR]
        if near:
            s = near[-1]
            x.update(release=s.release, dist=s.dist, side=s.side, lost=s.lost, arrival=s.arrival, seen_made=s.seen_made,
                     calls=s.calls, late=s.late, rows=[q for q in s.log if "stale" not in q], u=s.fit.axes[0].tolist())
        out.append(x)
    return out


if __name__ == "__main__":
    split, t0 = sys.argv[1], time.time()
    with ProcessPoolExecutor(8) as ex:
        res = [x for g in ex.map(game, cached(split).values()) for x in g]
    pickle.dump(res, open(ROOT / f"data/shots_{split}.pkl", "wb"))
    ok = [x for x in res if "rows" in x]
    hit = [(x["calls"]["lock"]["call"] == "IN") == bool(x["make"]) for x in ok if "lock" in x["calls"]]
    net = [x["seen_made"] == bool(x["make"]) for x in ok if x["seen_made"] is not None]
    print(f"{len(res)} clips, {sum(bool(x['tracks']) for x in res)} with a track, {len(ok)} with the shot found, "
          f"{len(hit)} locked, {sum(hit)} right, always OUT {sum(not x['make'] for x in res)}, "
          f"result read right {sum(net)}/{len(net)}, {sum(x['err'] is not None for x in res)} errors, {time.time() - t0:.0f}s")
