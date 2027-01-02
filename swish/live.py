"""Calls shots on a picture that keeps coming: the screen, or a file at normal speed.

Three threads: one takes pictures, one runs the detectors on the graphics card, one
follows the game. When they fall behind, pictures are skipped, never queued up.
"""
import time
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

import cv2
import numpy as np

from . import camera as cam
from .engine import Engine, row_of
from .predict import Prior, ShotFit
from .vision import H, W, Eyes

RATES = np.array([1 / 60, 1 / 50, 1 / 30, 1 / 25, 1 / 24])


class Clock:
    """Screen pictures arrive a little early or late. A TV picture does not, so
    each new one is put on the nearest tick of the broadcast's own frame rate."""

    def __init__(self):
        self.period, self.gaps, self.last, self.base, self.n = 1 / 30, [], None, None, 0

    def tick(self, t):
        """Arrival time of a new picture -> its time in the broadcast, tick number."""
        if self.last is None or t - self.last > 1.0:
            self.last, self.base, self.n = t, t, 0
            return self.base, 0
        self.gaps = (self.gaps + [t - self.last])[-90:]
        self.last = t
        if len(self.gaps) == 90:
            # skipped pictures only make gaps longer, so look at the short half
            g = np.mean(np.sort(self.gaps)[5:50])
            best = RATES[np.abs(np.log(RATES / g)).argmin()]
            if best != self.period:
                self.base, self.n, self.period, self.gaps = self.base + self.n * self.period, 0, best, []
        n = max(self.n + 1, round((t - self.base) / self.period))
        off = t - self.base - n * self.period
        self.base += 0.03 * off
        if abs(off) > 2 * self.period:
            self.base += off
        self.n = n
        return self.base + n * self.period, n


class Fresh:
    """Tells a new picture from a repeated one."""

    def __init__(self):
        self.small, self.recent = None, []

    def __call__(self, img):
        s = cv2.resize(cv2.cvtColor(img[::2, ::2], cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        d = 99.0 if self.small is None else float(cv2.absdiff(s, self.small).mean())
        new = d >= 0.05 and not (self.recent and d < 0.2 * np.median(self.recent))
        if new:
            self.small, self.recent = s, (self.recent + [d])[-5:]
        return new


def screen(monitor=1, window=None, area=None):
    """Yield (time, picture) from a monitor or window. area: x, y, w, h to cut out."""
    if not window:
        from mss import MSS
        with MSS() as capture:
            rect = capture.monitors[monitor]
            if area:
                x, y, w, h = area
                rect = dict(left=rect["left"] + x, top=rect["top"] + y, width=w, height=h)
            while True:
                start = time.perf_counter()
                yield start, np.asarray(capture.grab(rect))[:, :, :3].copy()
                time.sleep(max(0, 1 / 60 - (time.perf_counter() - start)))
    from windows_capture import WindowsCapture
    q = Queue(4)
    cap = WindowsCapture(cursor_capture=False, draw_border=False, window_name=window,
                         monitor_index=None if window else monitor)

    @cap.event
    def on_frame_arrived(frame, control):
        t = time.perf_counter()
        x, y, w, h = area or (0, 0, frame.width, frame.height)
        img = frame.frame_buffer[y:y + h, x:x + w, :3].copy()
        try:
            q.put_nowait((t, img))
        except Full:
            pass

    @cap.event
    def on_closed():
        q.put(None)

    control = cap.start_free_threaded()
    try:
        while (f := q.get()) is not None:
            yield f
    finally:
        control.stop()


def playing(it, origin=None):
    """A video file at the speed it was filmed."""
    t0 = None
    for t, img in it:
        if t0 is None:
            t0 = time.perf_counter() - t
            if origin is not None:
                origin.append(t0)
        time.sleep(max(0.0, t0 + t - time.perf_counter()))
        yield t0 + t, img


def warm_up(eyes):
    """Everything is slow the first time. Get that over with before the game."""
    import torch
    from torchvision.ops import nms
    img = np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)
    b = torch.rand(300, 4, device="cpu" if eyes.device == "cpu" else f"cuda:{eyes.device}") * 100
    b[:, 2:] += b[:, :2]
    nms(b, b[:, 0], 0.5)
    for _ in range(3):
        eyes.see(img)
        eyes._court(img)
        eyes.look(img, 0.0)
    eyes.reset()
    # a pretend camera and a pretend shot
    C, pts = cam.start("left"), np.random.default_rng(1).uniform([0, -7, 0], [9, 7, 0.01], (40, 3))
    pose = np.array([*cam.look_at(C, [5, 0, 1.5]), np.log(2000.0)])
    uv, one = cam.project(np.repeat(pose[None], 40, 0), C, 0.0, pts), np.tile([0.6, 0.8], (40, 1))
    cam.solve_clip([(pts, uv, one, np.ones(40))] * 3, "left")
    cam.move(pose, uv, uv + 1, 0.0)
    fit, t = ShotFit(C, 0.0, [6.0, 3.0, 2.6], Prior()), np.arange(8) / 30
    fit.update(t, np.repeat(pose[None], 8, 0), cam.project(np.repeat(pose[None], 8, 0), C, 0.0, fit.at(t)[0]))
    row_of(fit, "left", 6.7, 0.3, 8)


class Live:
    """Feed it a source of (time, picture). `latest()` gives what to show."""

    def __init__(self, source, sure="80", clock=True, at_release=False, twos=False, selective=False):
        self.eyes, self.eng = Eyes(joints=True), Engine.load(sure, twos, at_release, selective)
        warm_up(self.eyes)
        self.source, self.clock = source, Clock() if clock else None
        self.pics, self.seen = Queue(3), Queue(3)
        self.stop, self.lock, self.new = Event(), Lock(), Event()
        self.out = self.error = None
        self.count = dict(taken=0, skipped=0, done=0)
        self.input_lag = []             # arrival versus source schedule
        self.lag = []                   # seconds from picture to answer
        self.dark = 0                   # black pictures in a row
        for f in (self._take, self._detect, self._follow):
            Thread(target=self._guard, args=(f,), daemon=True).start()

    def _guard(self, f):
        try:
            f()
            if f != self._follow:  # downstream workers drain through the sentinel
                return
        except Exception as e:
            self.error = e
        self.stop.set()
        self.new.set()

    def _put(self, q, x):
        while not self.stop.is_set():
            try:
                return q.put(x, timeout=0.2)
            except Full:
                pass

    def _get(self, q):
        while not self.stop.is_set():
            try:
                return q.get(timeout=0.2)
            except Empty:
                pass

    def _take(self):
        fresh = Fresh()
        for at, img in self.source:
            if self.stop.is_set():
                break
            if not fresh(img):
                continue
            t, n = self.clock.tick(at) if self.clock else (at, 0)
            if self.clock and self.clock.period < 0.022 and n % 2:
                continue                # 60 a second is more than needed
            self.input_lag.append(max(0., time.perf_counter() - at))
            self.count["taken"] += 1
            self.dark = self.dark + 1 if img[::20, ::20].max() < 12 else 0
            if img.shape[:2] != (H, W):
                img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if img.shape[0] > H else cv2.INTER_LINEAR)
            try:
                self.pics.put_nowait((at, t, img))
            except Full:
                self.count["skipped"] += 1
        self._put(self.pics, None)

    def _detect(self):
        while (x := self._get(self.pics)) is not None:
            self._put(self.seen, (*x, *self.eyes.see(x[2])))
        self._put(self.seen, None)

    def _follow(self):
        while (x := self._get(self.seen)) is not None:
            at, t, img, boxes, people = x
            f = self.eyes.look(img, t, boxes, people)
            self.eng.capture_at = at
            shot = self.eng.feed(f)
            pose = self.eng.pose_now() if shot else None
            with self.lock:
                self.out = dict(at=at, t=t, img=img, frame=f, shot=shot, hint=self.eng.hint, pose=pose,
                                view=self.eng.view)
            self.count["done"] += 1
            self.lag.append(time.perf_counter() - at)
            self.new.set()

    def latest(self, wait=0.5):
        """The newest answer, or None if there is no new one."""
        self.new.wait(wait)
        self.new.clear()
        with self.lock:
            o, self.out = self.out, None
        return o
