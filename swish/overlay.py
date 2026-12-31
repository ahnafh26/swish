"""Draws the path, the frozen call and the live number on a frame."""
import cv2
import numpy as np

from . import camera as cam
from . import physics as ph

WHITE, GREY, DARK = (255, 255, 255), (170, 170, 170), (24, 20, 18)
COLOR = {"IN": (96, 200, 60), "OUT": (70, 70, 235), "TOO CLOSE": (40, 180, 245)}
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
    X = ph.flight(shot.fit.x[None, :3], shot.fit.x[None, 3:], ts)[0]
    p = cam.project(np.repeat(pose[None], len(X), 0), C, roll, X)
    for i in range(len(p) - 1):
        flown = ts[i] < now
        if flown or i % 2 == 0:
            a, b = (tuple(int(v) for v in np.clip(q, -5000, 5000)) for q in (p[i], p[i + 1]))
            cv2.line(img, a, b, WHITE if flown else (120, 220, 255), 3 if flown else 2, cv2.LINE_AA)


def panel(img, shot, score=None):
    """Release call (never changes), live number, and what happened."""
    x, y, w, h = 24, 96, 330, 150
    box(img, (x, y), (x + w, y + h), DARK)
    feet = shot.dist / 0.3048
    text(img, f"{feet:.0f} FT SHOT", (x + 14, y + 26), 0.55, GREY)
    first = shot.calls.get("release")
    text(img, "AT RELEASE", (x + 14, y + 54), 0.45, GREY)
    if first:
        text(img, first["call"], (x + 14, y + 82), 0.85, COLOR[first["call"]], 2)
        text(img, f"+{first['after']:.2f}s", (x + 14, y + 102), 0.42, GREY)
    lock = shot.calls.get("lock")
    text(img, "LOCKED" if lock else "LIVE", (x + 180, y + 54), 0.45, GREY)
    if lock:
        text(img, lock["call"], (x + 180, y + 82), 0.85, COLOR[lock["call"]], 2)
        text(img, f"+{lock['after']:.2f}s, {lock['left']:.2f}s early", (x + 180, y + 102), 0.42, GREY)
    else:
        text(img, f"{100 * shot.log[-1]['p']:.0f}%", (x + 180, y + 82), 0.85, WHITE, 2)
    p = shot.log[-1]["p"]
    cv2.rectangle(img, (x + 14, y + 120), (x + w - 14, y + 132), (70, 66, 62), -1)
    cv2.rectangle(img, (x + 14, y + 120), (x + 14 + int((w - 28) * p), y + 132),
                  COLOR["IN"] if p >= 0.5 else COLOR["OUT"], -1)
    if score:
        box(img, (x, y + h + 6), (x + w, y + h + 34), DARK)
        text(img, score, (x + 14, y + h + 26), 0.5, WHITE)
