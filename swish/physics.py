"""Ball flight and rim/backboard bounces.

World frame, metres: origin on the floor under the rim centre, +x out from the
baseline towards half court, +y to the side, +z up. The board is at negative x.
"""
import numpy as np

G = 9.81
BALL_R = 0.1195
RIM_Z = 3.048
RIM_R = 0.2286          # inner radius
TUBE = 0.008            # radius of the rim bar
RING = RIM_R + TUBE
BOARD_X = -0.381
BOARD_Y = 0.9144
BOARD_Z = (2.896, 3.962)
DRAG = 0.0140           # 0.5 * rho * Cd * area / mass, fits real flights best
LIFT = 0.0100           # backspin (Magnus), same units, measured on real flights


def accel(v, lift=None):
    """v (..., 3) -> acceleration with gravity, drag and backspin lift.

    lift: one number per ball, or None for the usual spin.
    """
    lift = LIFT if lift is None else np.asarray(lift)[..., None]
    sp = np.linalg.norm(v, axis=-1, keepdims=True)
    up = np.zeros_like(v)
    up[..., 2] = 1.0
    vh = v / np.maximum(sp, 1e-9)
    # lift is perpendicular to v, in the vertical plane of flight, pointing up
    perp = up - (up * vh).sum(-1, keepdims=True) * vh
    a = -DRAG * sp * v + lift * sp**2 * perp
    a[..., 2] -= G
    return a


def step(p, v, dt, lift=None):
    """One RK2 step (dt may be negative)."""
    vm = v + 0.5 * dt * accel(v, lift)
    return p + dt * vm, v + dt * accel(vm, lift)


def flight(p0, v0, ts, h=1 / 60, lift=None):
    """Positions of K balls at times ts relative to p0/v0, no contacts.

    p0, v0: (K, 3). Returns (K, len(ts), 3).
    """
    ts = np.asarray(ts, float)
    out = np.empty((len(p0), len(ts), 3))
    for sign in (1, -1):
        idx = np.where(ts >= 0 if sign > 0 else ts < 0)[0]
        idx = idx[np.argsort(np.abs(ts[idx]))]
        p, v, t = p0.astype(float), v0.astype(float), 0.0
        for i in idx:
            rest = abs(ts[i]) - t
            n = int(np.ceil(rest / h - 1e-9))
            for _ in range(n):
                p, v = step(p, v, sign * rest / n, lift)
            t = abs(ts[i])
            out[:, i] = p
    return out


def simulate(p0, v0, rest=0.55, fric=0.25, dt=0.002, tmax=4.5, lift=None):
    """Fly K balls until they drop in or fall below the rim.

    rest/fric may be scalars or (K,). Returns made, hit (touched rim or board),
    t (when it was settled) and cross (x, y where it first came down through rim
    height, NaN if it touched something first).
    """
    p, v = p0.astype(float).copy(), v0.astype(float).copy()
    k = len(p)
    lift = np.broadcast_to(LIFT if lift is None else lift, k).astype(float)
    rest = np.broadcast_to(rest, k).astype(float)
    fric = np.broadcast_to(fric, k).astype(float)
    made, done, hit = (np.zeros(k, bool) for _ in range(3))
    tdone = np.full(k, tmax)
    cross = np.full((k, 2), np.nan)
    t = 0.0
    while t < tmax and not done.all():
        i = np.where(~done)[0]
        # big steps while every live ball is far from the hoop
        far = np.linalg.norm(p[i] - [0, 0, RIM_Z], axis=1).min() - 1.3
        h = float(np.clip(far / 14, dt, 1 / 60))
        q, w = step(p[i], v[i], h, lift[i])
        t += h
        j = np.where(np.abs(q - [0, 0, RIM_Z]).max(1) < 1.6)[0]
        if len(j):
            q[j], w[j], touched = contacts(q[j], w[j], rest[i[j]], fric[i[j]])
            hit[i[j]] |= touched
        first = (p[i, 2] >= RIM_Z) & (q[:, 2] < RIM_Z) & np.isnan(cross[i, 0]) & ~hit[i]
        cross[i[first]] = q[first, :2]
        inside = np.hypot(q[:, 0], q[:, 1]) < RIM_R
        gate = RIM_Z - 0.12
        fell_in = inside & (q[:, 2] < gate) & (p[i, 2] >= gate)
        out = (q[:, 2] < RIM_Z - 0.35) & (w[:, 2] < 0)
        end = fell_in | out
        made[i[fell_in]] = True
        tdone[i[end]] = t
        done[i[end]] = True
        p[i], v[i] = q, w
    return dict(made=made, hit=hit, t=tdone, cross=cross)


def contacts(p, v, rest, fric):
    # rim: nearest point on the ring
    rho = np.maximum(np.hypot(p[:, 0], p[:, 1]), 1e-9)
    c = np.stack([p[:, 0] / rho * RING, p[:, 1] / rho * RING, np.full(len(p), RIM_Z)], 1)
    p, v, a = _bounce(p, v, c, BALL_R + TUBE, rest, fric)
    # board: nearest point on the rectangle
    c = np.stack([np.full(len(p), BOARD_X), np.clip(p[:, 1], -BOARD_Y, BOARD_Y),
                  np.clip(p[:, 2], *BOARD_Z)], 1)
    p, v, b = _bounce(p, v, c, BALL_R, np.minimum(rest + 0.12, 0.9), fric)
    return p, v, a | b


def _bounce(p, v, c, reach, rest, fric):
    d = p - c
    dist = np.linalg.norm(d, axis=1)
    n = d / np.maximum(dist, 1e-9)[:, None]
    vn = (v * n).sum(1)
    hit = (dist < reach) & (vn < 0)
    if hit.any():
        tang = v - vn[:, None] * n
        new = tang * (1 - fric)[:, None] - (rest * vn)[:, None] * n
        v = np.where(hit[:, None], new, v)
        p = np.where(hit[:, None], c + n * reach, p)
    return p, v, hit


def aim(p0, target, angle_deg):
    """Launch velocities from p0 (K,3) that come down through target (K,3)."""
    p0, target = np.atleast_2d(p0).astype(float), np.atleast_2d(target).astype(float)
    d = target - p0
    r = np.hypot(d[:, 0], d[:, 1])
    th = np.radians(np.broadcast_to(angle_deg, r.shape))
    extra = np.zeros_like(r)
    for _ in range(12):
        rr = r + extra
        den = 2 * np.cos(th) ** 2 * np.maximum(rr * np.tan(th) - d[:, 2], 0.05)
        s = np.sqrt(G * rr**2 / den)
        v0 = np.stack([s * np.cos(th) * d[:, 0] / r, s * np.cos(th) * d[:, 1] / r,
                       s * np.sin(th)], 1)
        extra += r - range_at_height(p0, v0, target[:, 2])
    return v0


def range_at_height(p0, v0, z):
    """Horizontal distance flown when the ball comes back down to height z."""
    p, v = p0.copy(), v0.copy()
    got = np.full(len(p), np.nan)
    for _ in range(200):
        q, w = step(p, v, 1 / 60)
        down = (w[:, 2] < 0) & (q[:, 2] < z) & np.isnan(got)
        f = np.clip((p[:, 2] - z) / np.maximum(p[:, 2] - q[:, 2], 1e-9), 0, 1)
        at = p + f[:, None] * (q - p)
        got = np.where(down, np.hypot(*(at - p0)[:, :2].T), got)
        p, v = q, w
        if not np.isnan(got).any():
            break
    return np.nan_to_num(got, nan=0.0)
