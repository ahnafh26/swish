"""From ball sightings so far to a make probability.

Everything here is causal: callers pass only the frames seen up to now.
"""
from dataclasses import dataclass, field

import numpy as np

from . import camera as cam
from . import physics as ph


@dataclass
class Prior:
    """What shots look like before seeing this one. Tuned on training games."""
    aim: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))  # along, across
    aim_sd: np.ndarray = field(default_factory=lambda: np.array([0.30, 0.09]))
    angle: float = 50.0
    angle_sd: float = 5.0
    p0_sd: np.ndarray = field(default_factory=lambda: np.array([0.45, 0.45, 0.35]))
    px: float = 1.0         # ball centre noise
    lift: float = ph.LIFT
    lift_sd: float = 0.003  # spin differs from shot to shot
    rest: tuple = (0.55, 0.08)
    fric: tuple = (0.25, 0.10)


def _fly(x, ts, h=1 / 30):
    """Positions at ts (increasing, >= 0) and the crossing of rim height."""
    p0, v0, lift = x[:, :3], x[:, 3:6], x[:, 6]
    pos = ph.flight(p0, v0, ts, h=1 / 60, lift=lift)
    p, v = p0.copy(), v0.copy()
    cross = np.full((len(p0), 2), np.nan)
    for _ in range(90):
        q, w = ph.step(p, v, h, lift)
        now = np.isnan(cross[:, 0]) & (w[:, 2] < 0) & (q[:, 2] < ph.RIM_Z)
        if now.any():
            f = (p[:, 2] - ph.RIM_Z) / np.maximum(p[:, 2] - q[:, 2], 1e-9)
            cross[now] = (p + f[:, None] * (q - p))[now, :2]
            if not np.isnan(cross).any():
                break
        p, v = q, w
    return pos, np.where(np.isnan(cross), p[:, :2], cross)


class ShotFit:
    """Gauss-Newton fit of the release state with priors, warm-started per frame."""

    def __init__(self, C, roll, release_xyz, prior=None):
        self.C, self.roll = np.asarray(C, float), roll
        self.p_ref = np.asarray(release_xyz, float)
        self.prior = prior or Prior()
        d = -self.p_ref[:2]
        self.dist = float(np.hypot(*d))
        u = d / max(self.dist, 1e-6)
        self.axes = np.array([u, [-u[1], u[0]]])     # along the shot, across it
        tgt = self.axes.T @ self.prior.aim
        self.x = np.concatenate([self.p_ref, ph.aim(
            self.p_ref, [tgt[0], tgt[1], ph.RIM_Z], self.prior.angle)[0], [self.prior.lift]])
        self.cov = None

    @classmethod
    def bounce(cls, C, roll, axes, prior):
        """A hop off the rim: starts near the hoop, could go anywhere."""
        f = cls.__new__(cls)
        f.C, f.roll, f.axes, f.cov = np.asarray(C, float), roll, axes, None
        f.p_ref = np.array([0.0, 0.0, ph.RIM_Z + 0.15])
        f.prior = Prior(aim=np.zeros(2), aim_sd=np.array([0.45, 0.35]), angle=80.0, angle_sd=60.0,
                        p0_sd=np.array([0.22, 0.22, 0.15]), px=prior.px, rest=prior.rest, fric=prior.fric,
                        lift=0.0, lift_sd=0.004)
        f.x = np.concatenate([f.p_ref, [0.05, 0.0, 2.5, 0.0]])
        return f

    def _res(self, x, ts, poses, uv, sd):
        """x (K, 7) -> residuals (K, M)."""
        pr = self.prior
        pos, cross = _fly(x, ts)
        k = len(x)
        out = []
        if len(ts):
            pj = cam.project(poses, self.C, self.roll, pos.transpose(1, 0, 2))
            out.append((((pj - uv[:, None]) / sd[:, None, None]).transpose(1, 0, 2)).reshape(k, -1))
        out.append((cross @ self.axes.T - pr.aim) / pr.aim_sd)
        out.append((x[:, :3] - self.p_ref) / pr.p0_sd)
        ang = np.degrees(np.arctan2(x[:, 5], np.hypot(x[:, 3], x[:, 4])))
        out.append((ang[:, None] - pr.angle) / pr.angle_sd)
        out.append((x[:, 6:7] - pr.lift) / pr.lift_sd)
        return np.concatenate(out, 1)

    def update(self, ts, poses, uv, sd=None, iters=6):
        """Refit on all sightings so far. ts are seconds since release (>= 0)."""
        ts, uv = np.asarray(ts, float), np.asarray(uv, float).reshape(-1, 2)
        poses = np.asarray(poses, float).reshape(-1, 3)
        sd = np.full(len(ts), self.prior.px) if sd is None else np.asarray(sd, float)
        x = self.x.copy()
        eps = np.array([1e-3] * 6 + [1e-4])
        m = 2 * len(ts)
        lam, last = 1e-6, None
        for _ in range(iters):
            r = self._res(np.vstack([x, x + np.diag(eps)]), ts, poses, uv, sd)
            r0, J = r[0], ((r[1:] - r[0]) / eps[:, None]).T
            w = np.ones(len(r0))
            w[:m] = 1 / np.sqrt(1 + (r0[:m] / 2.5) ** 2)     # outlier detections
            A = (J * w[:, None]).T @ J
            dx = -np.linalg.solve(A + lam * np.diag(np.diag(A)), (J * w[:, None]).T @ r0)
            # keep a wild first step on the court
            x = x + np.clip(dx, -3, 3)
            x[3:6] = np.clip(x[3:6], -17, 17)
            if np.abs(dx).max() < 1e-4:
                break
        self.x, self.cov = x, np.linalg.inv(A)
        self.cost = float((r0 ** 2).sum())
        self.rms = float(np.sqrt(np.mean(r0[:m] ** 2))) if m else 0.0
        return self

    def at(self, ts):
        """Fitted ball positions at times ts, shape (1, len(ts), 3)."""
        return ph.flight(self.x[None, :3], self.x[None, 3:6], ts, lift=self.x[6:7])

    def landing(self):
        """Mean and sd of the crossing point, (along, across) the shot, metres."""
        eps = np.array([1e-3] * 6 + [1e-4])
        X = np.vstack([self.x, self.x + np.diag(eps)])
        c = _fly(X, [])[1] @ self.axes.T
        J = ((c[1:] - c[0]) / eps[:, None]).T
        return c[0], J @ self.cov @ J.T

    def probability(self, n=400, seed=0, extra_sd=0.0):
        """Share of plausible balls that go in."""
        rng = np.random.default_rng(seed)
        val, vec = np.linalg.eigh((self.cov + self.cov.T) / 2)
        L = vec * np.sqrt(np.clip(val, 0, 4))
        X = self.x + rng.normal(size=(n, 7)) @ L.T
        if extra_sd:
            # leftover bias of the camera solve: shift the whole path a little
            X[:, :2] += rng.normal(0, extra_sd, (n, 2))
        pr = self.prior
        r = ph.simulate(X[:, :3], X[:, 3:6], np.clip(rng.normal(*pr.rest, n), 0.3, 0.8),
                        np.clip(rng.normal(*pr.fric, n), 0.0, 0.6), dt=0.004, lift=X[:, 6])
        return float(r["made"].mean()), float(r["hit"].mean())
