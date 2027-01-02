"""Replay every labeled three with the live settings, game by game, and count what was
missed, called and right. Both sets have been used before, so this checks coverage only.

    python scripts/coverage_now.py blind     # or season
"""
import csv
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

from replay import ROOT, THREE, Engine, record


def game(rows, engine_cls=Engine):
    spots, out = [], []
    for x in rows:
        e = engine_cls.load(twos=True)
        e.spots.extend(spots)
        for f in record(x["path"]):
            e.feed(f)
        spots = list(e.spots)
        # one track a clip: the last from three range, or else the last that was not lost
        s = ([s for s in e.shots if s.dist >= THREE] or [s for s in e.shots if not s.lost] or e.shots or [None])[-1]
        c = s.calls if s else {}
        out.append([x["path"], x["make"], s and round(s.release, 2), s and round(s.dist, 2), len(e.shots),
                    *(c[k]["call"] if k in c else "" for k in ("release", "lock"))])
    return out


if __name__ == "__main__":
    name, games = sys.argv[1], {}
    for x in pickle.load(open(ROOT / f"data/shots_{name}.pkl", "rb")):
        games.setdefault(x["game"], []).append(x)
    games = [sorted(v, key=lambda x: int(x["path"].split("/")[1][:-4])) for v in games.values()]
    with ProcessPoolExecutor(5) as ex:
        rows = [r for g in ex.map(game, games) for r in g]
    with open(ROOT / f"out/coverage_{name}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["clip", "made", "release", "metres", "tracks", "first", "lock"], *rows])
    for where, q in (("all", rows), ("placed in three range", [r for r in rows if r[3] and r[3] >= THREE]),
                     ("placed nearer", [r for r in rows if r[3] and r[3] < THREE])):
        first, lock = [r for r in q if r[5]], [r for r in q if r[6]]
        print(f"{name}, {where}: {len(q)} threes, {sum(r[2] is not None for r in q)} tracked, {len(first)} first reads, "
              f"{len(lock)} locked, {sum((r[6] == 'IN') == bool(r[1]) for r in lock)} right")
