"""Draws the path, the frozen call and the live number on a frame."""
import cv2
import numpy as np

from . import camera as cam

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
    X = shot.fit.at(ts)[0]
    p = cam.project(np.repeat(pose[None], len(X), 0), C, roll, X) + shot.shift
    for i in range(len(p) - 1):
        flown = ts[i] < now
        if flown or i % 2 == 0:
            a, b = (tuple(int(v) for v in np.clip(q, -5000, 5000)) for q in (p[i], p[i + 1]))
            cv2.line(img, a, b, WHITE if flown else (120, 220, 255), 3 if flown else 2, cv2.LINE_AA)


def panel(img, shot):
    """The release call (never changes), the live number and what happened."""
    x, y, w, h = 24, 96, 372, 158
    box(img, (x, y), (x + w, y + h), DARK)
    first, lock = shot.calls["release"], shot.calls.get("lock")
    last = shot.log[-1]
    a, b = x + 14, x + 204
    text(img, f"{shot.dist / 0.3048:.0f} FT SHOT", (a, y + 26), 0.55, GREY)

    text(img, "AT RELEASE", (a, y + 54), 0.45, GREY)
    text(img, first["call"], (a, y + 82), 0.85, COLOR[first["call"]], 2)
    text(img, f"{100 * first['p']:.0f}% to go in", (a, y + 104), 0.45, GREY)

    if shot.seen_made is not None:
        went = "IN" if shot.seen_made else "OUT"
        text(img, "IT WENT", (b, y + 54), 0.45, GREY)
        text(img, went, (b, y + 82), 0.85, COLOR[went], 2)
    elif last.get("hop") or last["t"] > shot.arrival:
        text(img, "ON THE RIM", (b, y + 54), 0.45, GREY)
        text(img, f"{100 * last['p']:.0f}%", (b, y + 82), 0.85, WHITE, 2)
    else:
        text(img, "LIVE", (b, y + 54), 0.45, GREY)
        text(img, f"{100 * last['p']:.0f}%", (b, y + 82), 0.85, WHITE, 2)
    if lock:
        text(img, f"called {lock['call']} {lock['left']:.1f}s early", (b, y + 104), 0.45, COLOR[lock["call"]])
    elif last["t"] > shot.arrival:
        text(img, "no call made", (b, y + 104), 0.45, GREY)
    p = last["p"]
    cv2.rectangle(img, (a, y + 124), (x + w - 14, y + 138), (70, 66, 62), -1)
    cv2.rectangle(img, (a, y + 124), (a + int((w - 28) * p), y + 138),
                  COLOR["IN"] if p >= 0.5 else COLOR["OUT"], -1)
