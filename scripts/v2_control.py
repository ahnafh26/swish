"""Can the same features learn anything at all? The make is not the only thing that
follows from a release, so ask for the others the same way: distance, arc, and
where the ball came down against the rim.

    python scripts/v2_control.py --cut release
"""
import sys

import numpy as np

from v2_data import ROOT, VIEWS, folds, rows
from v2_probe import squeeze

cut = sys.argv[sys.argv.index("--cut") + 1] if "--cut" in sys.argv else "release"
feats = [dict(zip(*(np.load(ROOT / f"data/feats/r2p1_{v}_{cut}.npz")[k] for k in ("path", "x")))) for v in VIEWS]
rs = [r for r in rows(season=False) if all(r["path"] in f for f in feats) and r["shot"]["rows"][-1]["left"] < 0.35]
x = np.hstack([np.stack([f[r["path"]] for r in rs]) for f in feats]).astype(np.float32)
f = folds([r["game"] for r in rs])
last = [r["shot"]["rows"][-1] for r in rs]
goals = {"distance of the shot": [r["feet"] for r in rs], "arc, angle at the rim": [q["angle"] for q in last],
         "long or short at the rim": [q["along"] for q in last], "left or right at the rim": [q["across"] for q in last],
         "how far off, either way": [np.hypot(q["along"], q["across"]) for q in last]}
print(f"\npictures up to {cut}, {len(rs)} threes: how much of each can be told (correlation, 0 is nothing, error about {1 / np.sqrt(len(rs)):.3f})")
# where the shot is from and where the camera stands also shift the measured landing point
q = np.array([[r["feet"], r["feet"] ** 2, s["side"] == "left", *s["u"], *s["C"][0], s["p_ref"][0], s["p_ref"][1]] for r in rs for s in [r["shot"]]], float)
q = (q - q.mean(0)) / q.std(0)
place = np.hstack([q, q[:, [2]] * q, q[:, [3]] * q, q[:, [4]] * q])
games = np.array([r["game"] for r in rs])


def explained(g):
    """What place, camera and arena alone say, learned from other games, then the game's own average."""
    p = np.zeros(len(g))
    for k in range(5):
        a, b = f != k, f == k
        p[b] = place[b] @ np.linalg.solve(place[a].T @ place[a] + 30 * np.eye(place.shape[1]), place[a].T @ (g[a] - g[a].mean())) + g[a].mean()
    r = g - p
    for n in set(games):
        r[games == n] -= r[games == n].mean()
    return r


goals |= {"  ... past place and arena: " + k: explained(np.clip(v, *np.quantile(v, [0.01, 0.99]))) for k, v in list(goals.items())[1:]}
for name, g in goals.items():
    g = np.clip(g, *np.quantile(g, [0.01, 0.99]))
    p = np.zeros(len(g))
    for k in range(5):
        a, b = f != k, f == k
        xa, xb = squeeze(x[a], x[b], 128)
        m = g[a].mean()
        w = np.linalg.solve(xa.T @ xa + 300 * np.eye(xa.shape[1]), xa.T @ (g[a] - m))
        p[b] = xb @ w
    print(f"{name:<54}{np.mean([np.corrcoef(p[f == k], g[f == k])[0, 1] for k in range(5)]):.3f}", flush=True)
