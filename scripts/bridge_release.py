"""Development-only fallback when hand separation precedes a broken ball track."""
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys

from replay import Engine, ROOT, record
import numpy as np


def rising_run(history, hint):
    """Bridge missing detections only with observed motion toward the rim."""
    end = history[-1]
    if not hint or end["ball"] is None or not .13 <= end["t"] - hint["t"] <= .36:
        return []
    indices = [i for i in range(max(0, len(history)-24), len(history))
               if history[i]["t"] >= hint["t"]-.04 and history[i]["ball"] is not None]
    if len(indices) < 4:
        return []
    es = [history[i] for i in indices]
    t = np.array([e["t"] for e in es])
    if t[-1]-t[0] < .12 or max(np.diff(t)) > .18:
        return []
    hoop = next((e["hoop"] for e in reversed(es) if e["hoop"] is not None), None)
    if hoop is None:
        return []
    xy = np.array([e["ball"][:2]-e["shift"] for e in es])
    vx, vy = np.polyfit(t-t[0], xy, 1)[0]
    dx = (hoop[0]+hoop[2])/2 - end["ball"][0]
    if vy >= -100 or dx*vx <= 0 or abs(dx) < 60:
        return []
    return indices


class Bridge(Engine):
    def _look_for_release(self, e):
        super()._look_for_release(e)
        if self.live or self.view is None or self.view[0] != self._side():
            return
        run = rising_run(self.h, self.hint)
        if run:
            self._catch_up()
            self._try_shot(e, run)


class HandOrigin(Bridge):
    """Try a hand-height origin when the normal foot-based fit is rejected."""
    def _try_shot(self, e, run, back=0., feet=None, box=None, dry=False):
        ok = super()._try_shot(e, run, back, feet, box, dry)
        if ok or dry or back or feet is not None or len(run) < 4 or not self.hint:
            return ok
        first = self.h[run[0]]
        if abs(first["t"]-self.hint["t"]) > .12 or any(self.h[k]["q"] is None for k in run):
            return False
        owner = self.hint["box"]
        if owner is None:
            return False
        from swish.engine import cam, HAND
        _, C, roll = self.view
        ray = cam.rays(self._poses([first]), roll, (first["ball"][:2]-self.rim_shift())[None])[0]
        if ray[2] >= -.02:
            return False
        origin = (C + ray * ((HAND-C[2])/ray[2]))[:2]
        if not 2 < np.linalg.norm(origin) < 9:
            return False
        return super()._try_shot(e, run, 1e-9, origin, owner)


class MovingShooter(Engine):
    """Shorten the stance history when a drive spans two different positions."""
    def _stand(self, es, feet):
        base = super()._stand(es, feet)
        if len(es) < 8 or es[0]["t"] - es[-1]["t"] < .45:
            return base
        n = sum(es[0]["t"] - g["t"] <= .30 for g in es)
        if n < 4:
            return base
        recent = super()._stand(es[:n], feet[:n])
        # Only correct a substantial inward move, not a jump in place.
        if np.linalg.norm(base) - np.linalg.norm(recent) > 1.25:
            return recent
        return base


def trial(x):
    frames = record(x["path"])
    def replay(cls):
        eng = cls.load(twos=True)
        for frame in frames:
            eng.feed(frame)
        matched = [s for s in eng.shots if abs(s.dist-x["metres"]) < 2.5]
        calls = matched[-1].calls if matched else {}
        lock = calls.get("lock")
        return [bool(matched), "release" in calls, bool(lock),
                bool(lock and (lock["call"] == "IN") == bool(x["make"])),
                len(eng.shots)-bool(matched), bool(eng.hints), bool(eng.shots)]
    cls = HandOrigin if "--hand" in sys.argv else MovingShooter if "--drive" in sys.argv else Bridge
    return replay(Engine), replay(cls)


if __name__ == "__main__":
    with open(ROOT / "data/shots_twos.pkl", "rb") as f:
        shots = pickle.load(f)
    missed = [x for x in shots if "calls" not in x]
    controls = np.random.default_rng(33).choice([x for x in shots if "calls" in x], 120, replace=False)
    name = "hand" if "--hand" in sys.argv else "drive" if "--drive" in sys.argv else "bridge"
    with ProcessPoolExecutor(5) as pool:
        for label, group in (("missed", missed), ("controls", controls)):
            pairs = np.array(list(pool.map(trial, group)))
            print(label, "match first lock correct extra hint track", pairs.sum(0).tolist(), flush=True)
            np.savez(ROOT / f"data/{name}_{label}.npz", pairs=pairs, paths=[x["path"] for x in group])
