"""Broadcast camera model: fixed position, moving pan / tilt / zoom.

World frame is the rim frame (physics.py). Image is 1280x720. A frame's pose is
(pan, tilt, log focal); position and roll are shared by the whole clip.
"""
import numpy as np
from scipy.optimize import least_squares

W, H = 1280, 720
CX, CY = W / 2, H / 2


def rot(pan, tilt, roll=0.0):
    """World -> camera rotation (camera x right, y down, z forward), batched."""
    pan, tilt = np.asarray(pan, float), np.asarray(tilt, float)
    cp, sp, ct, st = np.cos(pan), np.sin(pan), np.cos(tilt), np.sin(tilt)
    z = np.zeros_like(cp)
    # pan 0 looks along +y, positive pan turns right (+x); tilt > 0 looks down
    fwd = np.stack([sp * ct, cp * ct, -st], -1)
    right = np.stack([cp, -sp, z], -1)
    down = np.cross(fwd, right)
    c, s = np.cos(roll), np.sin(roll)
    return np.stack([c * right + s * down, -s * right + c * down, fwd], -2)


def project(pose, C, roll, X):
    """pose (T,3), X (T,3) or (T,N,3) -> pixels, same leading shape."""
    pose = np.asarray(pose, float)
    R = rot(pose[..., 0], pose[..., 1], roll)
    d = np.asarray(X, float) - C
    if d.ndim == 3:
        c = np.einsum("tij,tnj->tni", R, d)
        f = np.exp(pose[:, 2])[:, None]
    else:
        c = np.einsum("tij,tj->ti", R, d)
        f = np.exp(pose[:, 2])
    zc = np.maximum(c[..., 2], 0.1)
    return np.stack([CX + f * c[..., 0] / zc, CY + f * c[..., 1] / zc], -1)


def rays(pose, roll, uv):
    """Unit world directions through pixels uv (T,2), one pose each."""
    pose = np.atleast_2d(pose)
    R = rot(pose[:, 0], pose[:, 1], roll)
    f = np.exp(pose[:, 2])
    d = np.stack([(uv[:, 0] - CX) / f, (uv[:, 1] - CY) / f, np.ones(len(uv))], -1)
    d = np.einsum("tji,tj->ti", R, d)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def look_at(C, target):
    d = np.asarray(target, float) - C
    return np.arctan2(d[0], d[1]), np.arctan2(-d[2], np.hypot(d[0], d[1]))


def world_sign(side):
    """Right-hand hoops use a frame turned by 180 degrees, camera sits at +y."""
    return 1 if side == "left" else -1


def start(side):
    """Where the main camera sits: level with half court, up in the stands."""
    return np.array([12.6, -world_sign(side) * 32.0, 10.5])


def solve_clip(obs, side):
    """Fit one position/roll for the clip and a pose per frame.

    obs: per frame (world (N,3), pixels (N,2), direction (N,2), weight (N,)).
    Each row asks that the world point projects onto the pixel as measured along
    the direction, so a painted line only pins the camera across the line.
    Returns C, roll, poses, median error in px.
    """
    n = len(obs)
    fi = np.concatenate([np.full(len(o[0]), i) for i, o in enumerate(obs)])
    X, U, D, w = (np.concatenate([o[k] for o in obs]) for k in range(4))
    prior, psd = start(side), np.array([1.0, 4.0, 1.8])
    pose = [_first_pose(prior, *o) for o in obs]
    x0 = np.concatenate([prior, [0.0], np.ravel(pose)])

    def res(x):
        p = x[4:].reshape(n, 3)
        e = ((project(p[fi], x[:3], x[3], X) - U) * D).sum(1) * w
        return np.concatenate([e, (x[:3] - prior) / psd * 3, [x[3] / 0.01]])

    sp = np.zeros((len(X) + 4, 4 + 3 * n), np.uint8)
    sp[:, :4] = 1
    for i in range(n):
        sp[np.where(fi == i)[0], 4 + 3 * i:7 + 3 * i] = 1
    x = least_squares(res, x0, jac_sparsity=sp, loss="soft_l1", f_scale=2.0, x_scale="jac",
                      max_nfev=60).x
    p = x[4:].reshape(n, 3)
    err = np.abs(((project(p[fi], x[:3], x[3], X) - U) * D).sum(1))
    return x[:3], x[3], p, float(np.median(err))


def _first_pose(C, X, U, D, w):
    """Rough pan, tilt and zoom from how spread out the sightings are."""
    m = X.mean(0)
    pan, tilt = look_at(C, m)
    q = X - m
    r = np.sqrt((q[:, 0] ** 2).mean())          # court length runs across the picture
    f = U[:, 0].std() / max(r, 0.5) * np.linalg.norm(m - C) * 0.95
    f = float(np.clip(f, 900, 9000))
    p0 = np.array([pan - (U[:, 0].mean() - CX) / f, tilt - (U[:, 1].mean() - CY) / f, np.log(f)])
    return solve_pose(C, 0.0, X, U, D, w, p0, f_scale=30.0)


def solve_pose(C, roll, X, U, D, w, pose0, prior_sd=None, f_scale=2.0):
    """Pose of one frame with the camera position known."""
    def res(p):
        e = ((project(np.repeat(p[None], len(X), 0), C, roll, X) - U) * D).sum(1) * w
        return e if prior_sd is None else np.concatenate([e, (p - pose0) / prior_sd])

    return least_squares(res, pose0, loss="soft_l1", f_scale=f_scale, x_scale=[1e-2, 1e-2, 1e-1],
                         max_nfev=40).x


def move(prev, a, b, roll):
    """Pose after `prev`, from background points a (prev frame) -> b (this frame).

    The camera only rotates and zooms, so this needs no depth.
    """
    d = rays(np.repeat(prev[None], len(a), 0), roll, a)

    def res(p):
        R = rot(p[0], p[1], roll)
        c = d @ R.T
        f = np.exp(p[2])
        return np.concatenate([CX + f * c[:, 0] / c[:, 2] - b[:, 0],
                               CY + f * c[:, 1] / c[:, 2] - b[:, 1]])

    s = least_squares(res, prev, loss="soft_l1", f_scale=0.5, x_scale=[1e-3, 1e-3, 1e-2],
                      max_nfev=15)
    return s.x
