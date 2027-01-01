"""Reads a video and records what is visible in each frame.

Nothing here looks ahead: a frame's record depends on that frame and the one before.
"""
from dataclasses import dataclass
from pathlib import Path
from queue import Full, Queue
from threading import Event, Thread

import cv2
import numpy as np

from .camera import H, W
from .lines import side_of, snap

ROOT = Path(__file__).resolve().parent.parent
BALL, HOOP, PLAYER, REF = range(4)


@dataclass
class Frame:
    t: float
    boxes: np.ndarray                       # (N, 6) x1 y1 x2 y2 conf class
    flow: tuple = None                      # background points (prev, now)
    cut: bool = False
    lines: tuple = None                     # painted lines, on some frames (see lines.py)
    people: np.ndarray = None               # (N, 56) x1 y1 x2 y2 conf, 17 joints as x y conf

    def of(self, cls, conf=0.0):
        b = self.boxes
        return b[(b[:, 5] == cls) & (b[:, 4] >= conf)]


class Eyes:
    def __init__(self, models=ROOT / "models", device=0, court_every=6, joints=False):
        from . import nets          # slow to load, and only needed here
        global load, prepare, unpad
        load, prepare, unpad = nets.load, nets.prepare, nets.unpad
        self.ball = nets.Net(Path(models) / "ball.pt", device, conf=0.08)
        self.court = nets.Net(Path(models) / "court.pt", device, conf=0.05)
        self.pose = nets.Net(Path(models) / "pose.pt", device, conf=0.15) if joints else None
        self.device, self.every = device, court_every
        self.reset()

    def reset(self):
        self.prev = self.prev_boxes = self.prev_look = None
        self.n = self.blind = 0

    def spot(self, imgs):
        """Ball, hoops and players in a batch of 1280x720 pictures."""
        return [unpad(q).astype(float) for q in self.ball(load(imgs, self.device))]

    def see(self, img):
        """Boxes and joints of one 1280x720 picture, the work for the graphics card."""
        x = load([img], self.device)
        people = np.delete(unpad(self.pose(x)[0]), 5, 1).astype(float) if self.pose else None
        return unpad(self.ball(x)[0]).astype(float), people

    def look(self, img, t, boxes=None, people=None):
        """One frame (any size, BGR) -> Frame."""
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        if boxes is None:
            boxes, people = self.see(img)
        f = Frame(t, boxes, people=people)
        gray = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (W // 2, H // 2),
                          interpolation=cv2.INTER_AREA)
        if self.prev is not None:
            f.flow, f.cut = self._flow(gray, boxes)
        look = _edges(gray)
        if f.cut:
            # camera flashes break the tracking for a frame or two but the
            # picture is still the same picture, in a real cut it is not
            shift, same = _nudge(self.prev_look, look)
            self.blind += 1
            if same > 0.5 and self.blind <= 3:
                a = np.array([(x, y) for x in range(40, W, 200) for y in range(40, 300, 80)], np.float32)
                f.flow, f.cut = (a, a + np.float32(shift)), False
        else:
            self.blind = 0
        self.prev_look = look
        if self.n % self.every == 0 or f.cut:
            hoop = f.of(HOOP, 0.3)
            k = self._court(img) if len(hoop) else ()
            if len(k):
                pts = k[k[:, 4].argmax(), 6:].reshape(-1, 3)
                f.lines = snap(img, pts, side_of(hoop[hoop[:, 4].argmax()]), boxes[boxes[:, 5] != HOOP])
        self.prev, self.prev_boxes = gray, boxes
        self.n += 1
        return f

    def _court(self, img):
        """Court markings, looked for at three quarters of the size."""
        small = np.full((544, 960, 3), 114, np.uint8)
        small[2:542] = cv2.resize(img, (960, 540), interpolation=cv2.INTER_LINEAR)
        k = self.court(prepare([small], self.device))[0]
        k[:, 7::3] -= 2
        k[:, 6::3] *= 4 / 3
        k[:, 7::3] *= 4 / 3
        return k

    def _flow(self, gray, boxes):
        """Background motion since the last frame, measured at half size."""
        mask = np.full(gray.shape, 255, np.uint8)
        mask[:20] = 0
        mask[int(H * 0.43):] = 0                       # score bug and front rows
        for b in self.prev_boxes[self.prev_boxes[:, 5] != HOOP]:
            x1, y1, x2, y2 = (b[:4] / 2).astype(int)
            mask[max(y1 - 3, 0):y2 + 3, max(x1 - 3, 0):x2 + 3] = 0
        a = cv2.goodFeaturesToTrack(self.prev, 160, 0.01, 9, mask=mask)
        none = np.zeros((0, 2), np.float32)
        if a is None or len(a) < 12:
            return (none, none), True
        lk = dict(winSize=(17, 17), maxLevel=3)
        b, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, a, None, **lk)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, b, None, **lk)
        good = (ok & ok2).ravel().astype(bool) & (np.linalg.norm(back - a, axis=2).ravel() < 0.3)
        # half-size pixel centres back to full size
        a, b = a[good, 0] * 2 + 0.5, b[good, 0] * 2 + 0.5
        if len(a) < 12:
            return (none, none), True
        M, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.0)
        if M is None or inl.sum() < 12 or inl.mean() < 0.25:
            return (none, none), True
        i = inl.ravel().astype(bool)
        # a pan moves the picture a little each frame, a cut does not
        cut = np.median(np.linalg.norm(b[i] - a[i], axis=1)) > 90
        return (a[i], b[i]), bool(cut)


def _edges(gray):
    """Small edge picture of the stands that hardly changes with brightness."""
    g = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)[:80].astype(np.float32)
    g = np.log(cv2.GaussianBlur(g, (0, 0), 2) + 8)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def _nudge(a, b):
    """Shift from edge picture a to b in full-size pixels, and how alike they are."""
    m = cv2.matchTemplate(b, a[8:-8, 16:-16], cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(m)

    def fine(l, c, r):          # peak of a parabola through three scores
        d = l - 2 * c + r
        return 0.5 * (l - r) / d if d < 0 else 0.0

    dx = fine(m[y, x - 1], m[y, x], m[y, x + 1]) if 0 < x < m.shape[1] - 1 else 0.0
    dy = fine(m[y - 1, x], m[y, x], m[y + 1, x]) if 0 < y < m.shape[0] - 1 else 0.0
    return ((x + dx - 16) * W / 320, (y + dy - 8) * H / 180), best


def ahead(it, size=16):
    """Run a generator in a thread so decoding does not hold up the GPU."""
    q, end, stop = Queue(size), object(), Event()

    def put(x):
        while not stop.is_set():        # whoever was reading may have left
            try:
                return q.put(x, timeout=0.2)
            except Full:
                pass

    def work():
        try:
            for x in it:
                put(x)
                if stop.is_set():
                    return
            put(end)
        except BaseException as e:      # hand it to the reader
            put(e)
        finally:
            it.close()

    Thread(target=work, daemon=True).start()
    try:
        while (x := q.get()) is not end:
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        stop.set()


def frames(path, start=0.0, end=None):
    """Yield (t, image) from a video file, leaving out repeated frames.

    NBA clips are often 30 fps footage doubled to 60. A doubled frame says the
    ball stood still, which would ruin the speed estimate. Real 60 fps footage
    is thinned to 30, which is what everything here was tuned on.
    """
    v = cv2.VideoCapture(str(path))
    if not v.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = v.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(round(start * fps))
    if n:
        v.set(cv2.CAP_PROP_POS_FRAMES, n)
    small, recent, last = None, [], -1.0
    while end is None or n / fps < end:
        ok, img = v.read()
        if not ok:
            break
        s = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        d = 99.0 if small is None else float(cv2.absdiff(s, small).mean())
        same = d < 0.05 or (fps > 45 and recent and d < 0.35 * max(recent))
        recent = (recent + [d])[-3:]
        small = s
        if not same and n / fps - last > 0.025:
            last = n / fps
            yield n / fps, img
        n += 1
    v.release()
