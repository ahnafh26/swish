"""The three views of cut_views.py for the season clips, straight from the video.

    python scripts/season_views.py season      -> data/views/<clip>.npz, data/track/<clip>.npz

Quick look at every second frame to see when the ball gets to the hoop, close look
at the two seconds before. Clips where the shot is not found are written to a log.
"""
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from cut_views import AFTER, BEFORE, BODY, HANDS, WIDE, cut, follow, jpg, smooth  # noqa: E402
from find_release import arrivals, release  # noqa: E402
from swish.nets import Net, load, unpad  # noqa: E402
from swish.vision import H, W  # noqa: E402
import cv2  # noqa: E402

AHEAD = 2


def read(path, fps, start=0.0, length=None):
    """Times and frames, thinned to fps. Decoded in here: a pipe from ffmpeg is four times slower."""
    ts, out = [], []
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.codec_context.thread_type, v.codec_context.thread_count = "AUTO", 3
        zero = float((v.start_time or 0) * v.time_base)
        if start > 0:
            c.seek(int((start + zero) / v.time_base), stream=v)
        for f in c.decode(v):
            t = f.time - zero
            if length and t > start + length:
                break
            if t < start - 0.001 or (ts and t - ts[-1] < 1 / fps - 0.005):
                continue
            img = f.to_ndarray(format="bgr24")
            ts.append(t)
            out.append(img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA))
    return np.array(ts), out


def quick(path):
    return read(path, 10)


def detect(net, imgs):
    return [unpad(q).astype(np.float32) for a in range(0, len(imgs), 8) for q in net(load(imgs[a:a + 8]))]


def views(t, imgs, rows, t0):
    near = rows[rows[:, 0] > t0 - 0.5]
    tall = np.median(near[:, 4] - near[:, 2])
    out = [[], [], []]
    for s, img in zip(t, imgs):
        x1, _, x2, y2, wx, wy = (smooth(s, rows, c) for c in range(1, 7))
        if wx is None:
            return None
        out[0].append(jpg(cut(img, wx, wy, 0.75 * tall, HANDS)))
        out[1].append(jpg(cut(img, (x1 + x2) / 2, y2 - 0.62 * tall, 1.5 * tall, BODY)))
        out[2].append(jpg(cv2.resize(img, WIDE, interpolation=cv2.INTER_AREA)))
    return dict(t=t - t0, size=[[len(v) for v in q] for q in out], hands=np.concatenate(out[0]),
                body=np.concatenate(out[1]), wide=np.concatenate(out[2]), tall=tall)


def one(path, ts, imgs, ball, pose):
    when = arrivals(ts, detect(ball, imgs))
    if not when:
        return "no arrival"
    for at in when[::-1]:
        start = max(at - 2.9, 0)
        t, im = read(ROOT / "clips/bard" / path, 30, start, at - 0.3 - start)
        if not len(t):
            continue
        boxes, res = detect(ball, im), detect(pose, im)
        people = [np.delete(q, 5, 1) for q in res]
        got = release(t, boxes, people, at)
        if got is None:
            continue
        t0, box = got[0] - 1 / 30, got[1]     # seen one frame late, against the shots replay.py timed
        # walk the shooter's box back from the release
        body, b = [], box
        for s, p in sorted(zip(t, people), key=lambda q: -q[0]):
            if s > t0 + 0.01 or not len(p):
                continue
            w = np.minimum(b[2], p[:, 2]) - np.maximum(b[0], p[:, 0])
            h = np.minimum(b[3], p[:, 3]) - np.maximum(b[1], p[:, 1])
            i = np.clip(w, 0, None) * np.clip(h, 0, None)
            i = i / ((b[2] - b[0]) * (b[3] - b[1]) + (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) - i)
            if i.max() > 0.3:
                b = p[i.argmax(), :4]
                body.append((s, b))
        n = [len(p) for p in people]
        allp = np.concatenate(people)
        z = dict(t=t, frame=np.repeat(np.arange(len(n)), n), box=allp[:, :5], kp=allp[:, 5:].reshape(-1, 17, 3))
        rows = follow(dict(release=t0, body=body[::-1]), z) if body else None
        if rows is None or rows[-1, 0] < t0 - 0.15:
            continue
        q = (t > t0 - BEFORE) & (t < t0 + AFTER)
        v = views(t[q], [im[i] for i in np.flatnonzero(q)], rows, t0)
        if v is None or q.sum() < 20:
            continue
        m = [len(x) for x in boxes]
        for kind, d in (("track", dict(z, release=t0, arrival=at, ball=np.concatenate(boxes), ball_frame=np.repeat(np.arange(len(m)), m))),
                        ("views", v)):
            f = (ROOT / "data" / kind / path).with_suffix(".npz")
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, **d)
        return "ok"
    return "no release"


if __name__ == "__main__":
    cv2.setNumThreads(2)
    todo = [r["path"] for r in csv.DictReader(open(ROOT / "data/season.csv", encoding="utf8")) if r["split"] in sys.argv[1:]]
    if "back" in sys.argv:              # a second worker from the other end
        todo = todo[::-1]
    log = ROOT / "data/season_views.csv"
    done = {line.split(",")[0] for line in open(log)} if log.exists() else set()
    ball, pose = Net(ROOT / "models/ball.pt", conf=0.08), Net(ROOT / "models/pose.pt", conf=0.15)
    t0, n, ok, idle = time.time(), 0, 0, 0
    with ThreadPoolExecutor(2) as ex, open(log, "a") as out:
        while idle < 120:
            here = [p for p in todo if p not in done and (ROOT / "clips/bard" / p).exists()]
            if not here:
                if len(done) >= len(todo):
                    break
                idle += 1
                time.sleep(10)
                continue
            idle, jobs = 0, [ex.submit(quick, ROOT / "clips/bard" / p) for p in here[:AHEAD]]
            for i, p in enumerate(here):
                ts, im = jobs[i].result()
                jobs[i] = None
                other = p in {line.split(",")[0] for line in open(log)}
                if i + AHEAD < len(here):
                    jobs.append(ex.submit(quick, ROOT / "clips/bard" / here[i + AHEAD]))
                if other:
                    done.add(p)
                    continue
                try:
                    got = one(p, ts, im, ball, pose)
                except Exception as e:      # noqa: BLE001
                    got = "error " + repr(e).replace(",", ";")[:150]
                done.add(p)
                n, ok = n + 1, ok + (got == "ok")
                print(f"{p},{got}", file=out, flush=True)
                if n % 50 == 0:
                    print(n, "of", len(todo), ok, "ok", round(time.time() - t0), "s", flush=True)
    print("done", ok, "of", n)
