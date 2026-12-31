"""Fit the release spotter on clips with joints (cache_pose.py).

Scores are leave-one-game-out. The release time to learn from is where the
fitted flight and the ball part ways, so nobody marked these by hand.

    python scripts/fit_release.py train more
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from replay import record  # noqa: E402

from swish import model as M  # noqa: E402
from swish.engine import Engine  # noqa: E402
from swish.release import FILE, Release  # noqa: E402


def one(r):
    """Features of each frame up to just after the release, and their times."""
    e, spot, X, T = Engine(sims=1), Release(), [], []
    e._look_for_release = lambda *_: None
    for f in record(r["path"]):
        if f.t > r["release"] + 0.4:
            break
        e.feed(f)
        if f.t < r["release"] - 1.75:
            continue
        x = spot.push(f.t, e.h[-1]["ball"], e.h[-1]["shift"], f.people)
        if x is not None:
            X.append(x), T.append(f.t - r["release"])
    return r["game"], r["path"], np.array(X), np.array(T)


def learn(S):
    X = np.concatenate([s[2][s[3] < 0.2] for s in S])
    T = np.concatenate([s[3][s[3] < 0.2] for s in S])
    ok = np.abs(T) > 0.02
    return M.fit(X[ok], (T[ok] > 0).astype(float), np.where(T[ok] > -0.4, 1.0, 0.5), 10)


if __name__ == "__main__":
    shots = [r for s in sys.argv[1:] for r in pickle.load(open(ROOT / f"data/shots_{s}.pkl", "rb"))]
    shots = [r for r in shots if "rows" in r and not r["lost"]
             and (ROOT / "data/pose" / r["path"]).with_suffix(".npz").exists()]
    with ProcessPoolExecutor(5) as ex:
        S = [s for s in ex.map(one, shots, chunksize=8) if len(s[3]) > 15]
    games = sorted({s[0] for s in S})
    P = {}
    for k in range(min(len(games), 12)):
        out = set(games[k::12])
        w, b, m, sd = learn([s for s in S if s[0] not in out])
        for s in S:
            if s[0] in out:
                P[s[1]] = 1 / (1 + np.exp(-np.clip(b + (s[2] - m) / sd @ w, -30, 30)))
    print(len(S), "shots,", len(games), "games")
    for bar in (0.5, 0.6, 0.7, 0.8, 0.9):
        f = np.array([next((t for t, p in zip(s[3], P[s[1]]) if p > bar), np.nan) for s in S])
        early, none = f < -0.05, np.isnan(f)
        q = np.quantile(f[~early & ~none], [0.25, 0.5, 0.75, 0.9]).round(3)
        print(f"bar {bar}: too early {early.mean():.1%}, never {none.mean():.1%}, delay quarter/half/three quarters/90%", q)
    w, b, m, sd = learn(S)
    np.savez_compressed(FILE, w=w, b=b, mean=m, sd=sd, bar=0.8)
