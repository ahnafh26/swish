"""Paired clip replay for shots occluded by a raised defender. Development only."""
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys

from replay import ROOT, Engine, record
from swish.vision import PLAYER


class RaisedArms(Engine):
    def _free(self, e):
        if super()._free(e):
            return True
        # A player box includes the space between raised arms. Allow its
        # upper edge only around an independent hand-release signal.
        if not self.hint or abs(e["t"] - self.hint["t"]) > .20:
            return False
        x, y = e["ball"][:2]
        return not any(a < x < c and b + .18 * (d-b) < y < d
                       for a,b,c,d,*_ in e["f"].of(PLAYER, .3))


class AlternateShooter(Engine):
    """Only try the runner-up after a failed fit close to a hand release."""
    def _try_shot(self, e, run, back=0., feet=None, box=None, dry=False):
        accepted = super()._try_shot(e, run, back, feet, box, dry)
        if accepted or dry or feet is not None or back or not self.hint:
            return accepted
        if abs(self.h[run[0]]["t"] - self.hint["t"]) > .25:
            return False
        if any(self.h[k]["q"] is None for k in run):
            return False
        for _, other_feet, other_box in self._shooters(run[0])[1:3]:
            if super()._try_shot(e, run, feet=other_feet, box=other_box):
                return True
        return False


def check(x):
    frames = record(x["path"])
    def replay(cls):
        engine = cls.load(twos=True)
        for f in frames:
            engine.feed(f)
        near = [s for s in engine.shots if abs(s.dist - x["metres"]) < 2.5]
        call = near[-1].calls.get("lock") if near else None
        return (int(bool(near)), int(bool(call)), int(bool(call) and (call["call"]=="IN")==bool(x["make"])),
                len(engine.shots)-int(bool(near)))
    return replay(Engine), replay(AlternateShooter if "--alternate" in sys.argv else RaisedArms)


if __name__ == "__main__":
    import numpy as np
    with open(ROOT / "data/shots_twos.pkl", "rb") as f:
        shots = pickle.load(f)
    hard = [x for x in shots if "calls" not in x]
    good = [x for x in shots if "calls" in x]
    rng = np.random.default_rng(33)
    with ProcessPoolExecutor(3) as pool:
        for name, subset in (("missed", hard), ("controls", rng.choice(good, 120, replace=False))):
            pairs = np.array(list(pool.map(check, subset)))
            print(name, len(subset), "matched, locked, right, extra tracks", pairs.sum(0).tolist(), flush=True)
