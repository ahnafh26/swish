"""Finds the release in a clip that is known to hold one shot, without solving the
camera: see the ball arrive at the hoop, then go back to the hands that let it go."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from swish.release import Release  # noqa: E402
from swish.vision import BALL, HOOP  # noqa: E402


HOLD, GAP = 2, 0.3      # frames with the ball within this share of the body height of a wrist


def best(boxes, kind, low):
    q = boxes[(boxes[:, 5] == kind) & (boxes[:, 4] > low)]
    return q[q[:, 4].argmax()] if len(q) else None


def arrivals(ts, boxes):
    """Times the ball comes down to the hoop, having been far from it a second before."""
    rows = []
    for t, b in zip(ts, boxes):
        h, q = best(b, HOOP, 0.3), best(b, BALL, 0.2)
        if h is None or q is None:
            continue
        w = h[2] - h[0]
        rows.append([t, ((q[0] + q[2]) / 2 - (h[0] + h[2]) / 2) / w, ((q[1] + q[3]) / 2 - h[1]) / w])
    rows, out = np.array(rows).reshape(-1, 3), []
    for t, x, y in rows:
        if abs(x) < 0.9 and -1.3 < y < 0.5 and (not out or t - out[-1] > 1.5):
            ago = rows[(rows[:, 0] > t - 1.4) & (rows[:, 0] < t - 0.5)]
            if len(ago) and np.hypot(ago[:, 1], ago[:, 2]).max() > 3.5:
                out.append(t)
    return out


def held(t, box, past):
    """Did this person hold the ball just before t, and were the arms up at the end? Keeps out
    referees and coaches the ball flies past."""
    near, up = 0, False
    for s, at, p in past[::-1]:
        if s > t or t - s > 0.35:
            continue
        w = np.minimum(box[2], p[:, 2]) - np.maximum(box[0], p[:, 0])
        h = np.minimum(box[3], p[:, 3]) - np.maximum(box[1], p[:, 1])
        i = np.clip(w, 0, None) * np.clip(h, 0, None)
        i = i / ((box[2] - box[0]) * (box[3] - box[1]) + (p[:, 2] - p[:, 0]) * (p[:, 3] - p[:, 1]) - i)
        j = i.argmax()
        if i[j] < 0.3:
            continue
        box, k = p[j, :4], p[j, 5:].reshape(17, 3)
        tall, hands = box[3] - box[1], k[9:11][k[9:11, 2] > 0.3]
        if not len(hands):
            continue
        near += np.hypot(*(hands[:, :2] - at).T).min() < GAP * tall
        up |= t - s < 0.15 and hands[:, 1].min() < k[5:7, 1].mean()
    return near >= HOLD and up


def release(ts, boxes, people, arrival):
    """(time, box of the shooter) of the last moment the hands let go before the arrival."""
    spot, rows, past = Release.load(), [], []
    for t, b, p in zip(ts, boxes, people):
        if not arrival - 2.4 < t < arrival - 0.5 or p is None or not len(p):
            continue
        q, h = best(b, BALL, 0.15), best(b, HOOP, 0.3)
        if q is None:
            continue
        at = np.array([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2])
        shift = np.zeros(2) if h is None else np.array([(h[0] + h[2]) / 2, (h[1] + h[3]) / 2])
        past.append((t, at, p))
        c = spot.push(t, at, shift, p)
        if c is not None and spot.owner is not None:
            rows.append((t, c, spot.owner.copy()))
    for bar in (0.6, 0.25):
        hit = [r for r in rows if r[1] > bar]
        while hit:
            t, box = hit[-1][0], hit[-1][2]
            while hit and t - hit[-1][0] < 0.12:        # back to the first frame of this run
                t, _, box = hit.pop()
            if held(t, box, past):
                return t, box
    return None
