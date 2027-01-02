"""Locate the deepest reached release stage on development clips without tracks."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import pickle

from bridge_release import Bridge, ROOT, record, rising_run


class Probe(Bridge):
    stage = 0

    def _look_for_release(self, e):
        if self.hint:
            self.stage = max(self.stage, 1)
            if self.view is not None:
                self.stage = max(self.stage, 2)
                if rising_run(self.h, self.hint):
                    self.stage = max(self.stage, 3)
        super()._look_for_release(e)

    def _try_shot(self, e, run, *args, **kwargs):
        self.stage = max(self.stage, 4)
        if all(self.h[k]["q"] is not None for k in run):
            self.stage = max(self.stage, 5)
        return super()._try_shot(e, run, *args, **kwargs)

    def _shooters(self, *args, **kwargs):
        people = super()._shooters(*args, **kwargs)
        if people:
            self.stage = max(self.stage, 6)
        return people


def diagnose(path):
    eng = Probe.load(twos=True)
    for f in record(path):
        eng.feed(f)
    return (7 if eng.shots else eng.stage, bool(eng.hints))


if __name__ == "__main__":
    with open(ROOT / "data/shots_twos.pkl", "rb") as f:
        paths = [x["path"] for x in pickle.load(f) if not x["tracks"]]
    with ProcessPoolExecutor(2) as pool:
        print(Counter(pool.map(diagnose, paths)))
