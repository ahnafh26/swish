"""Draws the path, the frozen call and the live number on a frame."""
import cv2
import numpy as np

from . import camera as cam
from .engine import CLOSE

WHITE, GREY, DARK = (255, 255, 255), (170, 170, 170), (24, 20, 18)
COLOR = {"IN": (96, 200, 60), "OUT": (70, 70, 235)}
PANEL = 24, 540, 372, 158     # x, y, width, height
FONT = cv2.FONT_HERSHEY_DUPLEX


def text(img, s, at, size=0.7, color=WHITE, thick=1):
    cv2.putText(img, s, (int(at[0]), int(at[1])), FONT, size, color, thick, cv2.LINE_AA)


def box(img, a, b, color, alpha=0.8):
    x1, y1, x2, y2 = max(a[0], 0), max(a[1], 0), b[0], b[1]
    img[y1:y2, x1:x2] = (img[y1:y2, x1:x2] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def path(img, shot, pose, view):
    """The fitted flight, solid where flown and dotted where predicted."""
    _, C, roll = view
    now = shot.log[-1]["t"] - shot.release
    ts = np.arange(0, shot.arrival - shot.release + 1e-6, 1 / 30)
    if len(ts) < 2:
        return
    X = shot.fit.at(ts)[0]
    p = cam.project(np.repeat(pose[None], len(X), 0), C, roll, X) + shot.shift
    for i in range(len(p) - 1):
        flown = ts[i] < now
        if flown or i % 2 == 0:
            a, b = (tuple(int(v) for v in np.clip(q, -5000, 5000)) for q in (p[i], p[i + 1]))
            cv2.line(img, a, b, WHITE if flown else (120, 220, 255), 3 if flown else 2, cv2.LINE_AA)


BONES = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
HOT, COOL = (40, 150, 255), (215, 190, 90)
ARMS = 4        # the first four bones


def people(img, frame, shooter=None):
    """Everyone's joints. The shooter's arms stand out."""
    q = frame.people
    if q is None:
        return
    for p in q[q[:, 4] > 0.35]:
        k = p[5:].reshape(17, 3)
        mine = shooter is not None and _same(p[:4], shooter)
        for n, (a, b) in enumerate(BONES):
            if k[a, 2] > 0.4 and k[b, 2] > 0.4:
                color, w = (HOT, 4) if mine and n < ARMS else (WHITE, 3) if mine else (COOL, 2)
                cv2.line(img, tuple(k[a, :2].astype(int)), tuple(k[b, :2].astype(int)), color, w, cv2.LINE_AA)
        if mine:
            for x, y, c in k[9:11]:
                if c > 0.4:
                    cv2.circle(img, (int(x), int(y)), 5, HOT, -1, cv2.LINE_AA)


def _same(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i > 0.4 * ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def alert(img, hint):
    """The first frame or two after the ball leaves the hand: only the usual chance."""
    x, y, w, h = PANEL
    box(img, (x, y), (x + w, y + h), DARK)
    far = f"{hint['dist'] / 0.3048:.0f} FT SHOT" if hint["dist"] else "SHOT"
    text(img, far, (x + 14, y + 26), 0.55, GREY)
    text(img, "RELEASED", (x + 204, y + 26), 0.45, GREY)
    text(img, f"{100 * hint['p']:.0f}%", (x + 14, y + 100), 2.0, WHITE, 3)
    text(img, "usual from there", (x + 204, y + 96), 0.5, GREY)
    _bar(img, hint["p"])


def _bar(img, p):
    x, y, w = PANEL[0] + 14, PANEL[1] + 124, PANEL[2] - 28
    cv2.rectangle(img, (x, y), (x + w, y + 14), (70, 66, 62), -1)
    cv2.rectangle(img, (x, y), (x + int(w * p), y + 14), COLOR["IN"] if p >= 0.5 else COLOR["OUT"], -1)


def _faded(color):
    return tuple(int(0.45 * c + 0.55 * 110) for c in color)


def panel(img, shot):
    """IN or OUT in big letters: faded while it can still change, solid once locked."""
    x, y, w, h = PANEL
    box(img, (x, y), (x + w, y + h), DARK)
    lock, last = shot.calls.get("lock"), shot.log[-1]
    a, b = x + 14, x + 204
    p = lock["p"] if lock else last["p"]      # that call and its number both stay
    text(img, f"{shot.dist / 0.3048:.0f} FT SHOT", (a, y + 26), 0.55, GREY)
    if shot.late and not shot.calls:
        text(img, "TOO LATE", (a, y + 90), 1.0, GREY, 2)
        return
    if shot.late or (shot.over and not lock and "release" in shot.calls and not shot.selective):
        first = shot.calls["release"]
        text(img, "FIRST ONLY", (a, y + 62), .6, GREY)
        text(img, first["call"], (a, y + 105), 1.1, WHITE, 2)
        return
    if shot.selective and not lock and not shot.passed:
        text(img, "TRACKING", (a, y + 90), 1.0, GREY, 2)
        return
    if shot.passed:
        text(img, "PASS", (a, y + 90), 1.5, GREY, 3)
        return
    if not shot.calls:
        text(img, "AT THE RIM" if shot.dist < CLOSE else "NOT A THREE", (a, y + 76), 0.9, GREY, 2)
        text(img, "no call", (a, y + 106), 0.5, GREY)
        return
    if lock:
        early = "CALLED AT RELEASE" if lock.get("at_release") else f"LOCKED {max(lock.get('net_lead', lock['left']), 0):.1f}s EARLY"
        text(img, early, (b, y + 26), 0.45, GREY)
        text(img, lock["call"], (a, y + 100), 2.0, COLOR[lock["call"]], 4)
    else:
        lean = "IN" if last["p"] >= 0.5 else "OUT"
        text(img, "FIRST READ", (b, y + 26), 0.45, GREY)
        text(img, lean + "?", (a, y + 100), 2.0, _faded(COLOR[lean]), 2)
    if shot.seen_made is None:
        text(img, f"{100 * p:.0f}%", (b, y + 74), 1.0, WHITE, 2)
        text(img, "to go in" if last["t"] <= shot.arrival else "on the rim", (b, y + 100), 0.5, GREY)
    else:
        went = "IN" if shot.seen_made else "OUT"
        text(img, "IT WENT", (b, y + 62), 0.45, GREY)
        text(img, went, (b, y + 100), 1.1, COLOR[went], 2)
    _bar(img, p)


def draw(img, frame, shot, hint, pose, view, shown=None):
    """Everything for one frame. shown: an earlier shot to keep on the panel."""
    who = shot.body[-1][1] if shot and shot.body and frame.t - shot.body[-1][0] < 0.5 else hint["box"] if hint else None
    people(img, frame, who)
    if shot and pose is not None and frame.t < shot.arrival:
        path(img, shot, pose, view)
    if hint and not shot:
        alert(img, hint)
    elif shot or shown:
        panel(img, shot or shown)
