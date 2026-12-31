"""Snaps a rough court position onto the painted lines in the picture.

The keypoint model is a few pixels off in arenas it has not seen, which is as
much as the difference between a make and a miss. Painted lines are not.
"""
import cv2
import numpy as np

from .camera import CX, H, W
from .court import ARC, BASE, BREAK, CORNER, FOUL, HASH, LANE, SIDE, SLOT, side_points

# court points the model places well; the rest drift when they are cut off
SHARP = {SLOT[i] for i in (0, 1, 3, 4, 9, 12, 13, 14, 16, 17, 35, 36, 38, 39, 32, 29, 30, 31, 26, 27)}
HALF_LINE = 0.0254      # lines are 2 inches wide, rules measure to an edge


def _model():
    """Points on the middle of each painted line with their directions."""
    h, P, T = HALF_LINE, [], []

    def seg(a, b, step=0.25):
        a, b = np.array(a, float), np.array(b, float)
        n = max(int(np.linalg.norm(b - a) / step), 2)
        P.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
        T.append(np.repeat([(b - a) / np.linalg.norm(b - a)], n, 0))

    base = BASE - h
    seg((base, -SIDE), (base, SIDE))
    for s in (1, -1):
        seg((base, s * (SIDE + h)), (HASH + 4, s * (SIDE + h)))
        seg((BASE, s * (LANE - h)), (FOUL, s * (LANE - h)))
        seg((BASE, s * (CORNER - h)), (BREAK - 0.1, s * (CORNER - h)))
    seg((FOUL - h, -LANE), (FOUL - h, LANE))
    th0 = np.arctan2(CORNER, BREAK) - 0.03
    th = np.linspace(-th0, th0, 80)
    P.append(np.stack([np.cos(th), np.sin(th)], 1) * (ARC - h))
    T.append(np.stack([-np.sin(th), np.cos(th)], 1))
    return np.concatenate(P), np.concatenate(T)


PTS, DIRS = _model()


def _warp(M, p):
    q = np.c_[p, np.ones(len(p))] @ M.T
    return q[:, :2] / q[:, 2:]


def rough(court, side):
    """Homography from the keypoints of one end, or None."""
    X, U = [], []
    for i, p in side_points(side).items():
        if i in SHARP and court[i, 2] > 0.2 and 10 < court[i, 0] < W - 10 and 10 < court[i, 1] < H - 10:
            X.append(p[:2]), U.append(court[i, :2])
    if len(X) < 6:
        return None
    M, ok = cv2.findHomography(np.float32(X), np.float32(U), cv2.RANSAC, 12)
    return M if M is not None and ok.sum() >= 6 else None


def _find(img, M, reach, boxes):
    """Look along the normal of each projected line point for a painted line."""
    u = _warp(M, PTS)
    v = _warp(M, PTS + DIRS * 0.05) - u
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    n = np.stack([-v[:, 1], v[:, 0]], 1)
    ok = (u > reach + 8).all(1) & (u < [W - reach - 8, H * 0.93 - reach]).all(1)
    for b in boxes:
        ok &= ~((u[:, 0] > b[0] - 5) & (u[:, 0] < b[2] + 5) & (u[:, 1] > b[1] - 5) & (u[:, 1] < b[3] + 5))
    if ok.sum() < 30:
        return None
    u, v, n, X = u[ok], v[ok], n[ok], PTS[ok]
    # line width in pixels sets where "beside the line" is
    wide = np.linalg.norm(_warp(M, X + 0.05 * np.stack([-DIRS[ok][:, 1], DIRS[ok][:, 0]], 1)) - u, axis=1)
    side = np.clip(wide * 0.5 + 2.2, 2.5, 6)
    off = np.arange(-reach - 7, reach + 7.01, 0.5)
    along = np.array([-3, -1.5, 0, 1.5, 3])
    g = u[:, None, None] + n[:, None, None] * off[None, :, None, None] + v[:, None, None] * along[None, None, :, None]
    smp = cv2.remap(img, g[..., 0].reshape(len(u), -1).astype(np.float32),
                    g[..., 1].reshape(len(u), -1).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)
    prof = smp.reshape(len(u), len(off), len(along), 3).astype(np.float32).mean(2)
    k = np.round(side / 0.5).astype(int)
    idx = np.arange(len(off))
    core = (off >= -reach) & (off <= reach)
    rows = np.arange(len(u))[:, None]
    lo = prof[rows, np.clip(idx - k[:, None], 0, len(off) - 1)]
    hi = prof[rows, np.clip(idx + k[:, None], 0, len(off) - 1)]
    a, b = prof - lo, prof - hi
    ridge = np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0).max(2)
    ridge[:, ~core] = 0
    score = ridge * np.exp(-0.5 * (off / (0.6 * reach)) ** 2)
    j = score.argmax(1)
    peak = ridge[np.arange(len(u)), j]
    good = peak > 10
    if good.sum() < 25:
        return None
    # sub-pixel: weigh the samples around the peak
    w = np.stack([ridge[np.arange(len(u)), np.clip(j + d, 0, len(off) - 1)] for d in range(-4, 5)], 1) ** 2
    d = off[j] + (w * np.arange(-4, 5) * 0.5).sum(1) / np.maximum(w.sum(1), 1e-6)
    return X[good], (u + n * d[:, None])[good], n[good]


def _refit(M, X, U, n, rounds=6):
    """Homography update from point-to-line distances, robustly."""
    s = np.diag([1 / 6.0, 1 / 6.0, 1.0])
    h = (M @ np.linalg.inv(s))
    h = h / h[2, 2]
    Xs = X / 6.0
    for r in range(rounds):
        q = np.c_[Xs, np.ones(len(Xs))]
        z = q @ h[2]
        p = (q @ h.T)[:, :2] / z[:, None]
        e = ((p - U) * n).sum(1)
        c = max(1.48 * np.median(np.abs(e)), 0.6) * 2
        w = 1 / (1 + (e / c) ** 2)
        J = np.zeros((len(X), 8))
        for a in range(2):
            J[:, 3 * a:3 * a + 3] = n[:, a:a + 1] * q / z[:, None]
        J[:, 6:8] = -(p * n).sum(1)[:, None] * q[:, :2] / z[:, None]
        scale = np.linalg.norm(J, axis=0) + 1e-9
        A = (J / scale * w[:, None]).T @ (J / scale)
        dx = np.linalg.solve(A + 1e-4 * np.eye(8) * len(X) / 100, -(J / scale * w[:, None]).T @ e) / scale
        h = (h.ravel() + np.append(dx, 0)).reshape(3, 3)
    return h @ s, e


def snap(img, court, side, boxes):
    """Line sightings for one frame: (world xy, pixel, normal, side) or None."""
    M = rough(court, side)
    if M is None:
        return None
    img = cv2.GaussianBlur(img, (3, 3), 0)
    for reach in (18, 12, 8, 6):
        f = _find(img, M, reach, boxes)
        if f is None:
            return None
        M, e = _refit(M, *f)
    f = _find(img, M, 5, boxes)
    if f is None:
        return None
    X, U, n = f
    e = np.abs(((_warp(M, X) - U) * n).sum(1))
    ok = e < 2.5
    if ok.sum() < 40 or ok.mean() < 0.4:
        return None
    return X[ok], U[ok], n[ok], side


def side_of(hoop):
    return "left" if (hoop[0] + hoop[2]) / 2 < CX else "right"
