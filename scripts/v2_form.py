"""The shooter's form in numbers, and how far it is from that shooter's usual.

    python scripts/v2_form.py         measures every three, then scores it on left out games
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cut_views import overlap  # noqa: E402
from find_release import HOOP, best, release  # noqa: E402
from v2_data import ROOT, file, folds, report, rows  # noqa: E402
from v2_probe import habits, own, scored  # noqa: E402

WHEN = (-0.5, -0.35, -0.2, -0.1, -0.033, 0.0)
OUT = ROOT / "data/feats/form.npz"


def angle(a, b, c):
    u, v = a - b, c - b
    return np.degrees(np.arctan2(abs(u[0] * v[1] - u[1] * v[0]), (u * v).sum()))


def shooter(r):
    """Times to the release, joints of the shooter, hoop position. Nothing after the release."""
    if "shot" in r:
        s, z = r["shot"], np.load(file(r, "pose"))
        t0, left = s["release"], s["side"] == "left"
        box = min((b for b in s["body"] if b[0] <= t0 + 0.01), key=lambda b: abs(b[0] - t0), default=None)
        if box is None:
            return None
        box = np.array(box[1])
    else:
        z = np.load(file(r, "track"))
        n = range(len(z["t"]))
        balls = [z["ball"][z["ball_frame"] == i] for i in n]
        people = [np.hstack([z["box"][z["frame"] == i], z["kp"][z["frame"] == i].reshape(-1, 51)]) for i in n]
        got = release(z["t"], balls, people, float(z["arrival"]))
        if got is None:
            return None
        t0, box = float(z["release"]), got[1]
        hoops = [h for b in balls if (h := best(b, HOOP, 0.3)) is not None]
        left = bool(hoops) and np.mean([h[0] for h in hoops]) < 640
    ts, ks = [], []
    for i in np.flatnonzero(z["t"] <= t0 + 0.01)[::-1]:
        q = z["frame"] == i
        if not q.any():
            continue
        o = overlap(box, z["box"][q, :4])
        if o.max() < 0.3:
            continue
        box = z["box"][q][o.argmax(), :4]
        ts.append(z["t"][i] - t0)
        ks.append(z["kp"][q][o.argmax()])
    return (np.array(ts[::-1]), np.array(ks[::-1]), left) if len(ts) > 10 else None


def measure(r):
    got = shooter(r)
    if got is None or got[0][-1] < -0.07 or got[0][0] > -0.6:
        return None
    t, k, left = got
    k = k[..., :2].astype(float)
    near = t > -0.5
    tall = np.median(np.linalg.norm(k[near][:, 5:7].mean(1) - k[near][:, 15:17].mean(1), axis=1))
    if left:                                        # everyone shoots to the right
        k[..., 0] *= -1
        k = k[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]]
    hip = k[:, 11:13].mean(1)
    rel = (k - hip[:, None]) / tall
    at = [np.abs(t - w).argmin() for w in WHEN]
    out = list(rel[at][:, [0, 5, 6, 7, 8, 9, 10, 13, 14, 15, 16]].ravel())
    i = at[-1]
    hand = 0 if k[i, 9, 1] < k[i, 10, 1] else 1     # the higher wrist at the release shoots
    sh, el, wr, hp, kn, an = (j + hand for j in (5, 7, 9, 11, 13, 15))
    elbow = np.array([angle(*q[[sh, el, wr]]) for q in k])
    knee = np.array([angle(*q[[hp, kn, an]]) for q in k])
    foot = k[:, 15:17].mean(1)
    bend, top = knee[near].argmin(), rel[:, wr, 1]
    out += [*elbow[at], *knee[at], knee[near].min(), t[near][bend], -top[i], (elbow[i] - elbow[at[3]]) / 0.1,
            (top[at[3]] - top[i]) / 0.1, (hip[at[2]] - hip[i])[1] / tall, (hip[at[2]] - hip[i])[0] / tall,
            (foot[at[2]] - foot[i])[1] / tall, (foot[at[2]] - foot[i])[0] / tall, abs(k[at[1], 15, 0] - k[at[1], 16, 0]) / tall,
            (k[i, sh, 0] - hip[i, 0]) / tall, (k[i, wr, 0] - k[i, el, 0]) / tall, (k[i, wr, 0] - k[i, sh, 0]) / tall]
    return np.array(out, np.float32)


if __name__ == "__main__":
    rs = rows()
    if OUT.exists():
        z = np.load(OUT)
        old = dict(zip(z["path"], z["x"]))
        xs = [old.get(r["path"]) for r in rs]
    else:
        with ProcessPoolExecutor(5) as ex:
            xs = list(ex.map(measure, rs, chunksize=20))
    ok = np.array([x is not None and np.isfinite(x).all() for x in xs])
    rs = [r for r, q in zip(rs, ok) if q]
    x = np.clip(np.stack([x for x, q in zip(xs, ok) if q]), -400, 400)
    np.savez(OUT, path=[r["path"] for r in rs], x=x)
    y, games = np.array([r["make"] for r in rs]), np.array([r["game"] for r in rs])
    feet = np.array([[r["feet"], abs(r["feet"] - 24)] for r in rs])
    print(f"{len(rs)} of {len(ok)} threes measured, {x.shape[1]} numbers each")
    report("form, everyone together", scored(x, y, games), y, folds(games))
    report("form and distance", scored(x, y, games, feet), y, folds(games))
    known = np.array([r["player"] is not None for r in rs])
    rk, yk, gk, xk, fk = [r for r, q in zip(rs, known) if q], y[known], games[known], x[known], feet[known]
    hit = habits(rk, yk, gk)[:, None]
    report("shooter's own average + distance", scored(None, yk, gk, np.hstack([np.where(np.isnan(hit), yk.mean(), hit), fk])), yk, folds(gk))
    d = own(xk, rk, gk)
    ok = ~np.isnan(d[:, 0])
    usual = np.hstack([d[ok], np.abs(d[ok])])          # too much either way can both be a miss
    report("difference from own usual form", scored(usual, yk[ok], gk[ok]), yk[ok], folds(gk[ok]))
    who = np.array([r["player"] for r in rk])
    for p in sorted(set(who), key=lambda p: -(who == p).sum())[:5]:
        q = who == p
        report(f"  only {p}", scored(xk[q], yk[q], gk[q]), yk[q], folds(gk[q]))
