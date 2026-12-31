"""Reads a video and records what is visible in each frame.

Nothing here looks ahead: a frame's record depends on that frame and the one before.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import H, W

ROOT = Path(__file__).resolve().parent.parent
BALL, HOOP, PLAYER, REF = range(4)


@dataclass
class Frame:
    t: float
    boxes: np.ndarray                       # (N, 6) x1 y1 x2 y2 conf class
    flow: tuple = None                      # background points (prev, now)
    cut: bool = False
    court: np.ndarray = None                # (slots, 3) x y conf, on some frames

    def of(self, cls, conf=0.0):
        b = self.boxes
        return b[(b[:, 5] == cls) & (b[:, 4] >= conf)]


class Eyes:
    def __init__(self, models=ROOT / "models", device=0, court_every=6):
        from ultralytics import YOLO
        self.ball = YOLO(str(Path(models) / "ball.pt"))
        self.court = YOLO(str(Path(models) / "court.pt"))
        self.device, self.every = device, court_every
        self.reset()

    def reset(self):
        self.prev = self.prev_boxes = None
        self.n = 0

    def look(self, img, t):
        """One frame (any size, BGR) -> Frame."""
        if img.shape[:2] != (H, W):
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        half = self.device != "cpu"
        r = self.ball.predict(img, imgsz=1280, conf=0.08, iou=0.5, half=half,
                              device=self.device, verbose=False)[0].boxes
        boxes = np.concatenate([r.xyxy.cpu().numpy(), r.conf.cpu().numpy()[:, None],
                                r.cls.cpu().numpy()[:, None]], 1).astype(float)
        f = Frame(t, boxes)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.prev is not None:
            f.flow, f.cut = self._flow(gray, boxes)
        if self.n % self.every == 0 or f.cut:
            k = self.court.predict(img, imgsz=960, conf=0.05, half=half, device=self.device,
                                   verbose=False)[0]
            if len(k.boxes):
                f.court = k.keypoints.data[int(k.boxes.conf.argmax())].cpu().numpy()
        self.prev, self.prev_boxes = gray, boxes
        self.n += 1
        return f

    def _flow(self, gray, boxes):
        mask = np.full(gray.shape, 255, np.uint8)
        mask[:40] = 0
        mask[int(H * 0.86):] = 0                       # score bug and front rows
        for b in self.prev_boxes[self.prev_boxes[:, 5] != HOOP]:
            x1, y1, x2, y2 = b[:4].astype(int)
            mask[max(y1 - 6, 0):y2 + 6, max(x1 - 6, 0):x2 + 6] = 0
        a = cv2.goodFeaturesToTrack(self.prev, 220, 0.01, 14, mask=mask)
        none = np.zeros((0, 2))
        if a is None or len(a) < 12:
            return (none, none), True
        b, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, a, None, winSize=(21, 21), maxLevel=3)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, b, None, winSize=(21, 21), maxLevel=3)
        good = (ok & ok2).ravel().astype(bool) & (np.linalg.norm(back - a, axis=2).ravel() < 0.5)
        a, b = a[good, 0], b[good, 0]
        if len(a) < 12:
            return (none, none), True
        M, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.0)
        if M is None or inl.sum() < 12 or inl.mean() < 0.25:
            return (none, none), True
        i = inl.ravel().astype(bool)
        # a pan moves the picture a little each frame, a cut does not
        cut = np.median(np.linalg.norm(b[i] - a[i], axis=1)) > 90
        return (a[i].astype(np.float32), b[i].astype(np.float32)), bool(cut)


def frames(path, start=0.0, end=None):
    """Yield (t, image) from a video file, leaving out repeated frames.

    NBA clips are often 30 fps footage doubled to 60. A doubled frame says the
    ball stood still, which would ruin the speed estimate.
    """
    v = cv2.VideoCapture(str(path))
    if not v.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = v.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(round(start * fps))
    if n:
        v.set(cv2.CAP_PROP_POS_FRAMES, n)
    small, recent = None, []
    while end is None or n / fps < end:
        ok, img = v.read()
        if not ok:
            break
        s = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (320, 180), interpolation=cv2.INTER_AREA)
        d = 99.0 if small is None else float(cv2.absdiff(s, small).mean())
        same = d < 0.05 or (fps > 45 and recent and d < 0.35 * max(recent))
        recent = (recent + [d])[-3:]
        small = s
        if not same:
            yield n / fps, img
        n += 1
    v.release()
