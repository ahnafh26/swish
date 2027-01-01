"""Turn the NBA's 2015-16 ball tracking into shots as a broadcast camera would
have measured them, so the model can learn from 19,000 threes.

    python scripts/tracked.py get         # download, -> data/tracked/arcs.pkl
    python scripts/tracked.py film 0/4    # one part of the shots -> data/tracked/part0.pkl

Tracking data: github.com/RobRomijnders/RNN_basketball (Shah & Romijnders 2016).
Each arc is seen through the camera of a real clip with a similar shot, with that
clip's gaps, and with errors like ours. The fit that follows is the real one.
"""
import csv
import io
import os
import pickle
import sys
import tarfile
import urllib.request
from collections import defaultdict
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish import camera as cam  # noqa: E402
from swish.engine import row_of  # noqa: E402
from swish.predict import Prior, ShotFit  # noqa: E402

URL = "https://github.com/RobRomijnders/RNN_basketball/raw/HEAD/data/seq_all.csv.tar.gz"
OUT = ROOT / "data/tracked"
FT = 0.3048
LEFTS = (1.3, 1.15, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.04)
# errors of one broadcast. Makes still land wider than in our clips (11 cm against 8
# along the court), which is the tracking's own error
ERR = dict(px=0.6, C=(0.10, 0.9, 0.25), rim=(0.3, 1.2), feet=0.45, drift=0.2)
BIAS = 0.033    # metres the tracking puts makes short of the middle, along the court


def get(archive=None):
    """Arcs in metres in the rim frame, from just after release to the rim."""
    raw = tarfile.open(archive) if archive else tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(URL).read()))
    rows = defaultdict(list)
    for a in csv.reader(io.TextIOWrapper(raw.extractfile(raw.getnames()[0]))):
        if a[0]:
            rows[a[1]].append([float(v) for v in a[2:7]])
    out = []
    for k, v in rows.items():
        v = np.array(v)
        if v[0, 0] not in (1, 2) or len(v) < 25:
            continue
        p = np.stack([v[:, 1] - 5.25, v[:, 2] - 25, v[:, 3]], 1) * FT
        d = np.hypot(p[:, 0], p[:, 1])
        top = int(np.argmax(p[:, 2]))
        end = [i for i in range(top, len(p)) if p[i, 2] <= 10.8 * FT or d[i] < FT]
        if end and 6.4 < d[0] < 9.8 and 5 < top < 40:
            out.append(dict(game=k.split("_")[0], source_id=k, clock=float(v[0,4]), make=int(v[0, 0] == 1), p=p[:end[0] + 1]))
    return out


def smooth(p):
    """Tracking is 25 a second and a little rough: a smooth curve through it."""
    t = np.arange(len(p)) * 0.04
    c = [np.polyfit(t, p[:, i], n) for i, n in ((0, 2), (1, 2), (2, 3))]
    return lambda s: np.stack([np.polyval(q, s) for q in c], -1)


def film(shot, like, rng):
    """Rows of the live forecast for one tracked arc. like: a clip to copy."""
    C, roll = like["C"]
    ts, poses, _, conf = like["track"]
    f = smooth(shot["p"])
    late = rng.uniform(0.03, 0.09)              # the tracking starts just after the release
    q = lambda t: f(t - late)
    flight = (len(shot["p"]) - 1) * 0.04 + late
    # the clip's own sighting times, stretched to this flight
    t = ts * flight / max(like["arrival"] - like["release"], 0.5)
    ok = (t >= 0) & (t < flight - 0.03)
    t, poses, conf = t[ok], poses[ok], conf[ok]
    if len(t) < 6:
        return []
    X = q(t)
    true = C + rng.normal(0, ERR["C"])          # where the camera really is
    # the solved pose is right on the floor by the rim, so turn the true one to match
    aim = np.array([4.0, 0.0, 0.0])
    a, b = np.array(cam.look_at(C, aim)), np.array(cam.look_at(true, aim))
    real = poses.copy()
    real[:, :2] += b - a
    real[:, 2] += np.log(np.linalg.norm(true - aim) / np.linalg.norm(C - aim))
    uv = cam.project(real, true, roll, X)
    # the rim is lined up by eye, so take out what the camera error does there
    R = np.repeat([[0, 0, 3.048]], len(t), 0)
    uv -= np.median(cam.project(real, true, roll, R) - cam.project(poses, C, roll, R), 0)
    walk = np.cumsum(rng.normal(0, 1, (len(t), 2)), 0) * ERR["drift"] / np.sqrt(len(t))
    uv += rng.normal(0, ERR["rim"]) + walk + rng.normal(0, ERR["px"], uv.shape) * np.where(conf < 0.3, 2, 1)[:, None]
    ref = np.array([*(q(0.0)[:2] + rng.normal(0, ERR["feet"], 2)), 2.65])
    fit = ShotFit(C, roll, ref, Prior())
    dist = float(np.hypot(*ref[:2]))
    rows, last = [], 0
    for left in LEFTS:
        n = int((t <= flight - left).sum())
        if n < 4 or n == last or t[n - 1] < 0.12:
            continue
        last = n
        sd = np.where(conf[:n] < 0.3, 2.0, 1.0) * np.where(t[:n] < 0.05, 5.0, 1.0)
        fit.update(t[:n], poses[:n], uv[:n], sd)
        rows.append(row_of(fit, like["side"], dist, t[n - 1], n, track=(t[:n], poses[:n], uv[:n], conf[:n])))
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "get":
        arcs = get()
        pickle.dump(arcs, open(OUT / "arcs.pkl", "wb"))
        print(len(arcs), "threes,", round(np.mean([a["make"] for a in arcs]), 3), "made")
        raise SystemExit
    k, n = map(int, sys.argv[2].split("/"))
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
    arcs = pickle.load(open(OUT / "arcs.pkl", "rb"))[:limit]
    clips = [r for r in [r for s in ("train", "more") for r in pickle.load(open(ROOT / f"data/shots_{s}.pkl", "rb"))]
             if "rows" in r and not r["lost"] and r["rows"][-1]["left"] < 0.3]
    at = np.array([r["p_ref"][:2] for r in clips])
    rng, out = np.random.default_rng(k), []
    for i in range(k, len(arcs), n):
        a = arcs[i]
        a = {**a, "p": a["p"] + [BIAS, 0, 0]}
        p = a["p"][0, :2]
        # a mirrored shot is just as good, half of them are flipped
        if rng.random() < 0.5:
            a = {**a, "p": a["p"] * [1, -1, 1]}
            p = p * [1, -1]
        near = np.argsort(np.hypot(*(at - p).T))[:12]
        try:
            rows = film(a, clips[rng.choice(near)], rng)
        except np.linalg.LinAlgError:
            continue
        if len(rows) >= 4:
            out.append(dict(id=i, game=a["game"], make=a["make"], rows=rows))
    pickle.dump(out, open(OUT / f"part{k}.pkl", "wb"))
    print(k, len(out), "filmed", flush=True)

