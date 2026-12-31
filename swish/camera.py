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
    s = world_sign(side)
    return np.array([11.0, -s * 27.0, 9.0])


def solve_clip(obs, side, C0=None):
    """Fit one position/roll and a pose per frame.

    obs: list of (world (N,3), pixels (N,2), weight (N,)). Returns C, roll,
    poses, rms error in px.
    """
    s = world_sign(side)
    n = len(obs)
    fi = np.concatenate([np.full(len(o[0]), i) for i, o in enumerate(obs)])
    X = np.concatenate([o[0] for o in obs])
    U = np.concatenate([o[1] for o in obs])
    w = np.concatenate([o[2] for o in obs])
    prior = start(side)
    psd = np.array([5.0, 9.0, 4.0])
    best = None
    for back in ((0.75, 1.0, 1.35) if C0 is None else (None,)):
        C = np.array(C0, float) if back is None else prior * [1, back, back]
        pose = []
        for o in obs:
            m = o[0].mean(0)
            pan, tilt = look_at(C, m)
            r = np.linalg.norm(o[0][:, None] - o[0][None], axis=-1).max()
            q = np.linalg.norm(o[1][:, None] - o[1][None], axis=-1).max()
            f = q / max(r, 1) * np.linalg.norm(m - C) * 1.05
            pan += -(o[1][:, 0].mean() - CX) / f
            tilt += -(o[1][:, 1].mean() - CY) / f
            pose.append([pan, tilt, np.log(f)])
        x0 = np.concatenate([C, [0.0], np.ravel(pose)])

        def res(x):
            p = x[4:].reshape(n, 3)
            e = (project(p[fi], x[:3], x[3], X) - U) * w[:, None]
            return np.concatenate([e.ravel(), (x[:3] - prior) / psd, [x[3] / 0.02]])

        sp = np.zeros((2 * len(X) + 4, 4 + 3 * n), np.uint8)
        sp[:, :4] = 1
        for k, i in enumerate(fi):
            sp[2 * k:2 * k + 2, 4 + 3 * i:7 + 3 * i] = 1
        sol = least_squares(res, x0, jac_sparsity=sp, loss="soft_l1", f_scale=3.0,
                            x_scale="jac", max_nfev=60)
        if best is None or sol.cost < best.cost:
            best = sol
    x = best.x
    p = x[4:].reshape(n, 3)
    err = np.linalg.norm(project(p[fi], x[:3], x[3], X) - U, axis=1)
    return x[:3], x[3], p, float(np.median(err))


def solve_pose(C, roll, X, U, w, pose0, prior_sd=None):
    """Pose of one frame with the camera position known."""
    def res(p):
        e = (project(np.repeat(p[None], len(X), 0), C, roll, X) - U) * w[:, None]
        if prior_sd is None:
            return e.ravel()
        return np.concatenate([e.ravel(), (p - pose0) / prior_sd])

    s = least_squares(res, pose0, loss="soft_l1", f_scale=3.0, x_scale=[1e-2, 1e-2, 1e-1],
                      max_nfev=30)
    return s.x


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
