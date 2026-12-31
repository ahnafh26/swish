"""The inner loops, compiled. Same rules as physics.py and camera.py, one ball
at a time in plain numbers."""
import numpy as np
from numba import njit


@njit(cache=True)
def accel(vx, vy, vz, lift, drag, g):
    sp = np.sqrt(vx * vx + vy * vy + vz * vz)
    s = max(sp, 1e-9)
    hx, hy, hz = vx / s, vy / s, vz / s
    d, up = -drag * sp, lift * sp * sp
    return (d * vx - up * hz * hx, d * vy - up * hz * hy, d * vz + up * (1 - hz * hz) - g)


@njit(cache=True)
def step(p, v, dt, lift, drag, g):
    """One RK2 step in place."""
    ax, ay, az = accel(v[0], v[1], v[2], lift, drag, g)
    mx, my, mz = v[0] + 0.5 * dt * ax, v[1] + 0.5 * dt * ay, v[2] + 0.5 * dt * az
    ax, ay, az = accel(mx, my, mz, lift, drag, g)
    p[0] += dt * mx
    p[1] += dt * my
    p[2] += dt * mz
    v[0] += dt * ax
    v[1] += dt * ay
    v[2] += dt * az


@njit(cache=True)
def flight(p0, v0, ts, order, h, lift, drag, g, out):
    """Positions at times ts, visited in the given order (away from zero)."""
    for k in range(len(p0)):
        p, v, t = p0[k].copy(), v0[k].copy(), 0.0
        for i in order:
            rest = abs(ts[i]) - t
            n = int(np.ceil(rest / h - 1e-9))
            for _ in range(n):
                step(p, v, np.sign(ts[i]) * rest / n, lift[k], drag, g)
            t = abs(ts[i])
            out[k, i] = p


@njit(cache=True)
def crossing(p0, v0, h, lift, drag, g, z):
    """Where each ball comes down through height z."""
    out = np.empty((len(p0), 2))
    for k in range(len(p0)):
        p, v = p0[k].copy(), v0[k].copy()
        found = False
        for _ in range(int(3 / h)):
            x, y, w = p[0], p[1], p[2]
            step(p, v, h, lift[k], drag, g)
            if v[2] < 0 and p[2] < z:
                f = (w - z) / max(w - p[2], 1e-9)
                out[k, 0], out[k, 1] = x + f * (p[0] - x), y + f * (p[1] - y)
                found = True
                break
        if not found:
            out[k, 0], out[k, 1] = p[0], p[1]
    return out


@njit(cache=True)
def fall_time(p, v, lift, drag, g, z):
    p, v = p.copy(), v.copy()
    for i in range(240):
        step(p, v, 1 / 60, lift, drag, g)
        if v[2] < 0 and p[2] < z:
            return (i + 1) / 60
    return 4.0


@njit(cache=True)
def bounce(p, v, cx, cy, cz, reach, rest, fric):
    dx, dy, dz = p[0] - cx, p[1] - cy, p[2] - cz
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    if dist >= reach:
        return False
    s = max(dist, 1e-9)
    n = (dx / s, dy / s, dz / s)
    vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2]
    if vn >= 0:
        return False
    for i, c in enumerate((cx, cy, cz)):
        v[i] = (v[i] - vn * n[i]) * (1 - fric) - rest * vn * n[i]
        p[i] = c + n[i] * reach
    return True


@njit(cache=True)
def simulate(p0, v0, rest, fric, dt, tmax, lift, drag, g, rim_z, rim_r, ring, tube, ball, bx, by, bz0, bz1):
    n = len(p0)
    made, hit = np.zeros(n, np.bool_), np.zeros(n, np.bool_)
    tdone, cross = np.full(n, tmax), np.full((n, 2), np.nan)
    for k in range(n):
        p, v, t = p0[k].copy(), v0[k].copy(), 0.0
        while t < tmax:
            far = np.sqrt(p[0] ** 2 + p[1] ** 2 + (p[2] - rim_z) ** 2) - 1.3
            h = min(max(far / 14, dt), 1 / 60)
            z = p[2]
            step(p, v, h, lift[k], drag, g)
            t += h
            if max(abs(p[0]), abs(p[1]), abs(p[2] - rim_z)) < 1.6:
                rho = max(np.hypot(p[0], p[1]), 1e-9)
                a = bounce(p, v, p[0] / rho * ring, p[1] / rho * ring, rim_z, ball + tube, rest[k], fric[k])
                b = bounce(p, v, bx, min(max(p[1], -by), by), min(max(p[2], bz0), bz1), ball,
                           min(rest[k] + 0.12, 0.9), fric[k])
                hit[k] = hit[k] or a or b
            if z >= rim_z and p[2] < rim_z and not hit[k] and np.isnan(cross[k, 0]):
                cross[k, 0], cross[k, 1] = p[0], p[1]
            gate = rim_z - 0.12
            if np.hypot(p[0], p[1]) < rim_r and p[2] < gate and z >= gate:
                made[k] = True
                break
            if p[2] < rim_z - 0.35 and v[2] < 0:
                break
        tdone[k] = min(t, tmax)
    return made, hit, tdone, cross


@njit(cache=True)
def move(prev, d, b, roll, cx, cy, soft, iters):
    """Pan, tilt and log zoom that put world directions d onto pixels b."""
    x = prev.copy()
    cr, sr = np.cos(roll), np.sin(roll)
    for _ in range(iters):
        cp, sp, ct, st = np.cos(x[0]), np.sin(x[0]), np.cos(x[1]), np.sin(x[1])
        f = np.exp(x[2])
        A, g = np.zeros((3, 3)), np.zeros(3)
        for i in range(len(d)):
            q0, q1, q2 = d[i]
            along = sp * q0 + cp * q1
            fwd = ct * along - st * q2
            right = cp * q0 - sp * q1
            down = -st * along - ct * q2
            # how those three change with pan and tilt
            fp, rp, dp = ct * right, -along, -st * right
            ft, dt = down, -fwd
            u, w = cr * right + sr * down, -sr * right + cr * down
            up, wp = cr * rp + sr * dp, -sr * rp + cr * dp
            ut, wt = sr * dt, cr * dt
            z = max(fwd, 0.05)
            r = (cx + f * u / z - b[i, 0], cy + f * w / z - b[i, 1])
            J = ((f * (up * z - u * fp) / z ** 2, f * (ut * z - u * ft) / z ** 2, f * u / z),
                 (f * (wp * z - w * fp) / z ** 2, f * (wt * z - w * ft) / z ** 2, f * w / z))
            for e in range(2):
                k = 1 / np.sqrt(1 + (r[e] / soft) ** 2)
                for m in range(3):
                    g[m] += k * J[e][m] * r[e]
                    for l in range(3):
                        A[m, l] += k * J[e][m] * J[e][l]
        for m in range(3):
            A[m, m] *= 1 + 1e-9
        s = np.linalg.solve(A, g)
        x -= s
        if np.abs(s).max() < 1e-8:
            break
    return x


@njit(cache=True)
def _seen(C, roll, pose, X, out):
    """Pixels of one world point for one camera."""
    cp, sp, ct, st = np.cos(pose[0]), np.sin(pose[0]), np.cos(pose[1]), np.sin(pose[1])
    a, b, c = X[0] - C[0], X[1] - C[1], X[2] - C[2]
    right = cp * a - sp * b
    down = -st * sp * a - st * cp * b - ct * c
    ahead = max(sp * ct * a + cp * ct * b - st * c, 0.1)
    cr, sr = np.cos(roll), np.sin(roll)
    f = np.exp(pose[2])
    out[0] = 640 + f * (cr * right + sr * down) / ahead
    out[1] = 360 + f * (-sr * right + cr * down) / ahead


@njit(cache=True)
def _clip_errors(x, fi, X, U, D, w, prior, psd, e):
    uv = np.empty(2)
    n = len(X)
    for i in range(n):
        k = 4 + 3 * fi[i]
        _seen(x[:3], x[3], x[k:k + 3], X[i], uv)
        e[i] = ((uv[0] - U[i, 0]) * D[i, 0] + (uv[1] - U[i, 1]) * D[i, 1]) * w[i]
    for j in range(3):
        e[n + j] = (x[j] - prior[j]) / psd[j] * 3
    e[n + 3] = x[3] / 0.01
    c = 0.0
    for v in e:
        c += 8 * (np.sqrt(1 + v * v / 4) - 1)       # soft l1, 2 px
    return c


@njit(cache=True)
def solve_clip(x, fi, X, U, D, w, prior, psd, iters=60):
    """Camera position, roll and all poses at once (Levenberg-Marquardt)."""
    n, m = len(X), len(x)
    e, e2 = np.empty(n + 4), np.empty(n + 4)
    J = np.zeros((n, 7))
    uv, y = np.empty(2), np.empty(7)
    step = np.array([1e-3, 1e-3, 1e-3, 1e-6, 1e-6, 1e-6, 1e-6])
    cost, lam = _clip_errors(x, fi, X, U, D, w, prior, psd, e), 1e-3
    for _ in range(iters):
        A, g = np.zeros((m, m)), np.zeros(m)
        for i in range(n):
            k = 4 + 3 * fi[i]
            for j in range(4):
                y[j] = x[j]
            for j in range(3):
                y[4 + j] = x[k + j]
            for j in range(7):
                keep = y[j]
                y[j] = keep + step[j]
                _seen(y[:3], y[3], y[4:7], X[i], uv)
                v = ((uv[0] - U[i, 0]) * D[i, 0] + (uv[1] - U[i, 1]) * D[i, 1]) * w[i]
                J[i, j] = (v - e[i]) / step[j]
                y[j] = keep
            s = 1 / np.sqrt(1 + e[i] * e[i] / 4)
            for a in range(7):
                p = a if a < 4 else k + a - 4
                g[p] += s * J[i, a] * e[i]
                for b in range(7):
                    A[p, b if b < 4 else k + b - 4] += s * J[i, a] * J[i, b]
        for j in range(4):
            d = 3 / psd[j] if j < 3 else 100.0
            s = 1 / np.sqrt(1 + e[n + j] ** 2 / 4)
            g[j] += s * d * e[n + j]
            A[j, j] += s * d * d
        done = False
        for _ in range(8):
            B = A.copy()
            for j in range(m):
                B[j, j] *= 1 + lam
                B[j, j] += 1e-9
            new = x - np.linalg.solve(B, g)
            c = _clip_errors(new, fi, X, U, D, w, prior, psd, e2)
            if c < cost:
                done = cost - c < 1e-7 * cost
                x, cost, lam = new, c, max(lam / 5, 1e-9)
                e[:] = e2
                break
            lam *= 6
        else:
            break
        if done:
            break
    return x, cost


@njit(cache=True)
def _pose_errors(p, C, roll, X, U, D, w, p0, psd, soft, e):
    uv = np.empty(2)
    n = len(X)
    for i in range(n):
        _seen(C, roll, p, X[i], uv)
        e[i] = ((uv[0] - U[i, 0]) * D[i, 0] + (uv[1] - U[i, 1]) * D[i, 1]) * w[i]
    for j in range(3):
        e[n + j] = (p[j] - p0[j]) / psd[j]
    c = 0.0
    for v in e:
        c += np.sqrt(1 + (v / soft) ** 2) - 1
    return c


@njit(cache=True)
def solve_pose(C, roll, X, U, D, w, p0, psd, soft, iters=40):
    """Pan, tilt and log zoom of one frame, camera position known."""
    n = len(X)
    p, e, e2, J = p0.copy(), np.empty(n + 3), np.empty(n + 3), np.zeros((n + 3, 3))
    cost, lam = _pose_errors(p, C, roll, X, U, D, w, p0, psd, soft, e), 1e-3
    for _ in range(iters):
        for j in range(3):
            q = p.copy()
            q[j] += 1e-6
            _pose_errors(q, C, roll, X, U, D, w, p0, psd, soft, e2)
            J[:, j] = (e2 - e) / 1e-6
        A, g = np.zeros((3, 3)), np.zeros(3)
        for i in range(n + 3):
            s = 1 / np.sqrt(1 + (e[i] / soft) ** 2)
            for a in range(3):
                g[a] += s * J[i, a] * e[i]
                for b in range(3):
                    A[a, b] += s * J[i, a] * J[i, b]
        done = True
        for _ in range(8):
            B = A.copy()
            for j in range(3):
                B[j, j] = B[j, j] * (1 + lam) + 1e-9
            q = p - np.linalg.solve(B, g)
            c = _pose_errors(q, C, roll, X, U, D, w, p0, psd, soft, e2)
            if c < cost:
                done = cost - c < 1e-9 * (cost + 1e-9)
                p, cost, lam = q, c, max(lam / 5, 1e-9)
                e[:] = e2
                break
            lam *= 6
        if done:
            break
    return p
