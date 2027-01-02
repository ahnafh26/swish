"""Goes through a broadcast frame by frame, spots shots and calls them.

`Engine.feed` only ever knows the frames it has been given, so a call made at
time t uses nothing after t.
"""
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import camera as cam
from . import physics as ph
from . import result
from .model import TWOS, Model
from .predict import Prior, ShotFit
from .release import Release
from .vision import BALL, HOOP, PLAYER, Frame

RIM = np.array([0.0, 0.0, ph.RIM_Z])
FAR = 0.13      # seconds of free flight wanted before believing a release
NEAR = 0.06     # the same when the hands were seen letting go
THREE = 5.9     # metres, feet nearer than this are not taken for a three
CLOSE = 2.0     # metres, nearer than this it is mostly layups and dunks: followed, never called
HAND = 2.8      # metres up, the ball when it leaves a jump shooter's hand
LAST = 0.3      # seconds before the rim when a shot is locked whatever the chance

SPOTS = 30      # camera solves remembered over cuts, the camera does not move in a game
MID = 12.73     # metres from a rim to half court

LINE = -0.734, -0.474    # log odds of a three at 7.5 m, and per metre further out


@dataclass
class Shot:
    release: float                  # when the ball left the hand
    seen: float                     # when we were sure of that
    side: str
    dist: float                     # metres from the rim
    feet: np.ndarray
    fit: ShotFit
    hint: dict = None               # the first alert, from the hands
    first: int = 0                  # index of the release frame
    log: list = field(default_factory=list)     # one dict per frame
    arrival: float = 0.0            # expected time at the rim
    seen_made: bool = None          # did it go in, read from the video afterwards
    rim: list = field(default_factory=list)     # hoop and balls from just before arrival
    at_rim: tuple = None            # when and where it was last seen by the hoop
    hop: list = field(default_factory=list)     # sightings since the last rim touch
    hop_fit: ShotFit = None
    hops: int = 0
    calls: dict = field(default_factory=dict)       # "release" and "lock"
    selective: bool = False
    late: bool = False
    passed: bool = False
    over: bool = False
    lost: bool = False
    shift: np.ndarray = None        # picture offset of the rim, see Engine.rim_shift
    track: tuple = None             # times, poses, ball pixels used in the last fit
    body: list = field(default_factory=list)    # (t, box) of the shooter, oldest first


class Engine:
    def __init__(self, prior=None, model=None, sims=300, bar=(0.3, 0.7), result=None, spot=None, last=LAST, twos=False, at_release=False, selective=False, near=None):
        """near: (model, bar) for shots from inside three range, the same as for threes if left out.
        bar: lock OUT below the first number and IN above the second.
        last: seconds before the rim by which every shot is locked, None for never.
        at_release: lock the first read, sure or not."""
        self.prior, self.model, self.sims = prior or Prior(), model, sims
        self.bar, self.last, self.twos, self.at_release = bar, last, twos, at_release
        if selective and (twos or at_release):
            raise ValueError("selective mode requires in-flight threes")
        self.selective, self.near = selective, near
        self.capture_at = None
        self.result = result
        self.spot = spot                 # sees the hands let go, needs joints
        self.shots, self.hints = [], []
        self.spots = deque(maxlen=SPOTS)        # where this game's camera was found to be
        self.clear()

    @classmethod
    def load(cls, sure="80", twos=False, at_release=False, selective=False):
        """The trained engine. sure: how strict to be with calls, see Model.bars.
        twos: call nearer shots too, which the model never learned."""
        m = Model.load()
        n = Model.load(TWOS) if twos and TWOS.exists() else None
        return cls(model=m, bar=m.bars[sure], near=n and (n, n.bars[sure]), result=result.Result.load(), spot=Release.load(), twos=twos,
                   at_release=at_release, selective=selective)

    def clear(self):
        self.h = deque(maxlen=420)       # recent frames of this camera shot
        self.shift = np.zeros(2)
        self.view = None                 # (side, C, roll)
        self.live = None
        self.hint = None                 # the hands just let go, not confirmed yet
        self.quiet_until = -1.0
        if self.spot:
            self.spot.clear()

    # ---- per frame -------------------------------------------------------
    def feed(self, f: Frame):
        """Returns the live Shot or None."""
        if f.cut:
            if self.live:
                self.live.over = True
            self.clear()
        if f.flow is not None and len(f.flow[0]):
            self.shift = self.shift + np.median(f.flow[1] - f.flow[0], axis=0)
        e = dict(f=f, t=f.t, shift=self.shift.copy(), ball=None, hoop=None, pose=None, q=None)
        hoops = f.of(HOOP, 0.3)
        if len(hoops):
            e["hoop"] = hoops[hoops[:, 4].argmax()]
        self.h.append(e)
        e["ball"] = self._pick_ball(f)
        if self.spot:
            self._watch_hands(e)
        if self.live:
            self._follow(e)
        elif f.t > self.quiet_until:
            self._look_for_release(e)
        s = self.live
        if s and s.over:
            self.live = None
            self.quiet_until = f.t + 0.3
        return s

    def _pick_ball(self, f):
        """(x, y, r, conf) of the ball, following the recent track."""
        b = f.of(BALL)
        if not len(b):
            return None
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                      (b[:, 2] - b[:, 0] + b[:, 3] - b[:, 1]) / 4, b[:, 4]], 1)
        past = [e for e in list(self.h)[-10:-1] if e["ball"] is not None]
        if past:
            last = past[-1]
            at = last["ball"][:2] - last["shift"]
            gap = max(f.t - last["t"], 1e-3)
            if len(past) > 2 and last["t"] > past[-3]["t"]:
                o = past[-3]
                vel = (at - (o["ball"][:2] - o["shift"])) / (last["t"] - o["t"])
                at = at + vel * gap
            d = np.linalg.norm(c[:, :2] - self.shift - at, axis=1)
            ok = d < 18 + 1100 * gap
            if ok.any():
                i = np.where(ok)[0][np.argmax((c[:, 3] - d / 60)[ok])]
                j = c[:, 3].argmax()
                if not (c[j, 3] > 0.6 and c[i, 3] < 0.25):
                    return c[i]
        j = c[:, 3].argmax()
        return c[j] if c[j, 3] > 0.35 else None

    # ---- camera ----------------------------------------------------------
    def _side(self):
        """Which end is in the picture. A wide shot has its hoop on the outside."""
        x = [(e["hoop"][0] + e["hoop"][2]) / 2 for e in self.h if e["hoop"] is not None]
        return "left" if np.median(x[-20:]) < cam.CX else "right"

    def _obs(self, e, side):
        """World points and pixels of one frame for the camera solve."""
        if e.get("obs_side") == side:
            return e["obs"]
        ln = e["f"].lines
        if ln is not None and ln[3] == side:
            k = max(1, len(ln[0]) // 70)
            X = np.c_[ln[0][::k], np.zeros(len(ln[0][::k]))]
            U, D, w = ln[1][::k], ln[2][::k], np.full(len(X), 0.7)
        else:
            X, U, D, w = np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        if e["hoop"] is not None:
            r = rim_px(e["hoop"], side)
            X, U = np.vstack([X, RIM, RIM]), np.vstack([U, r, r])
            D, w = np.vstack([D, [1, 0], [0, 1]]), np.append(w, [1.0, 1.0])
        e["obs"], e["obs_side"] = (X, U, D, w), side
        return e["obs"]

    def _solve_view(self):
        """Camera position from what has been seen so far. True if usable."""
        side = self._side()
        now = self.h[-1]["t"]
        keys = [e for e in self.h if e["f"].lines is not None and e["hoop"] is not None
                and now - e["t"] < 5
                and ((e["hoop"][0] + e["hoop"][2]) / 2 < cam.CX) == (side == "left")]
        keys = [e for e in keys if len(self._obs(e, side)[0]) >= 30]
        if len(keys) < 3:
            return self._known_spot(side, now)
        pick = keys if len(keys) <= 9 else [keys[i] for i in np.linspace(0, len(keys) - 1, 9).astype(int)]
        C, roll, poses, err = cam.solve_clip([self._obs(e, side) for e in pick], side)
        odd = np.abs(poses[:, 2] - np.median(poses[:, 2])) > 0.6
        if odd.any() and (~odd).sum() >= 3:     # one bad reading of the lines spoils it all
            for e, o in zip(pick, odd):
                if o:
                    e["f"].lines = None
            pick = [e for e, o in zip(pick, odd) if not o]
            C, roll, poses, err = cam.solve_clip([self._obs(e, side) for e in pick], side)
        if err > 3 or np.abs((C - cam.start(side)) / [5, 16, 7]).max() > 1:
            return self._known_spot(side, now)
        self.spots.append((side, C, roll))
        self._use_view(side, C, roll, pick, poses, now)
        return True

    def _known_spot(self, side, now):
        """Too little court in the picture to find the camera, but it stands where it
        stood for the shots before. Then only its direction is left to find."""
        if len(self.spots) < 3:
            return False
        spots = np.array([[*(C if s == side else [2 * MID - C[0], -C[1], C[2]]), roll] for s, C, roll in self.spots])
        C, roll = np.median(spots[:, :3], 0), float(np.median(spots[:, 3]))
        keys = [e for e in self.h if now - e["t"] < 8 and e["f"].lines is not None and e["f"].lines[3] == side
                and len(self._obs(e, side)[0]) >= 30]
        pick, poses, errs = [], [], []
        for e in keys if len(keys) <= 9 else [keys[i] for i in np.linspace(0, len(keys) - 1, 9).astype(int)]:
            X, U, D, w = o = self._obs(e, side)
            p = cam.solve_pose(C, roll, *o, cam._first_pose(C, *o))
            err = np.median(np.abs(((cam.project(np.repeat(p[None], len(X), 0), C, roll, X) - U) * D).sum(1)))
            if err < 5:
                pick, poses, errs = pick + [e], poses + [p], errs + [err]
        if not pick or np.median(errs) > 4:
            return False
        self._use_view(side, C, roll, pick, poses, now)
        return True

    def _use_view(self, side, C, roll, pick, poses, now):
        self.view, self.view_t = (side, C, roll), now
        for e in self.h:
            e["pose"] = e["q"] = None
        for e, p in zip(pick, poses):
            e["pose"] = p
        self._chain(pick[0])

    def _chain(self, first):
        """Relative poses through background motion, from `first` onwards."""
        roll, prev = self.view[2], None
        for e in self.h:
            if e is first:
                e["q"] = e["pose"].copy()
            elif prev is not None and prev["q"] is not None:
                self._next(prev, e, roll)
            prev = e

    def _catch_up(self):
        """Carry the camera pose on to frames that arrived since the solve."""
        h = list(self.h)
        k = len(h) - 1
        while k > 0 and h[k]["q"] is None:
            k -= 1
        for a, b in zip(h[k:], h[k + 1:]):
            if a["q"] is not None:
                self._next(a, b, self.view[2])

    def _next(self, prev, e, roll):
        a, b = e["f"].flow if e["f"].flow is not None else ((), ())
        if len(a) > 60:
            a, b = a[::len(a) // 45], b[::len(b) // 45]
        e["q"] = cam.move(prev["q"], a, b, roll) if len(a) >= 8 else prev["q"].copy()

    def _key(self, e):
        """Absolute pose for a keyframe once the view is known."""
        side, C, roll = self.view
        if e["pose"] is None and e["f"].lines is not None and e["q"] is not None:
            o = self._obs(e, side)
            if len(o[0]) >= 30:
                e["pose"] = cam.solve_pose(C, roll, *o, e["q"], np.array([.02, .02, .03]))

    def pose_now(self):
        """Camera pose of the newest frame, for drawing."""
        e = self.h[-1]
        return self._poses([e])[0] if self.view and e["q"] is not None else None

    def _poses(self, es):
        """Smoothed poses: flow chain, moved onto the average of the keyframes."""
        keys = [e for e in self.h if e["pose"] is not None and e["q"] is not None]
        kt = np.array([e["t"] for e in keys])
        kd = np.array([e["pose"] - e["q"] for e in keys])
        med = np.median(kd, 0)
        ok = np.abs(kd - med).max(1) < 0.02
        if ok.sum() >= 2:
            kt, kd = kt[ok], kd[ok]
        out = []
        for e in es:
            w = np.exp(-np.abs(kt - e["t"]) / 1.0)
            out.append(e["q"] + (w[:, None] * kd).sum(0) / w.sum())
        return np.array(out)

    def rim_shift(self):
        """How far the rim we see sits from where the camera solve puts it.

        The solve is pinned to the floor and is a few pixels off up in the air,
        differently in each arena. The ball gets the same shift taken out.
        """
        es = [e for e in list(self.h)[-150:] if e["q"] is not None and e["hoop"] is not None
              and e["hoop"][4] > 0.5][::4]
        if len(es) < 4:
            return np.zeros(2)
        side, C, roll = self.view
        p = cam.project(self._poses(es), C, roll, np.repeat(RIM[None], len(es), 0))
        d = np.array([rim_px(e["hoop"], side) for e in es]) - p
        return np.clip(np.median(d, 0), -30, 30)

    def rim_shifts(self, es, poses):
        """The same per frame, from the rim seen within a sixth of a second of it.

        The rim is the one thing the ball is judged against, so a camera pose that
        drifts by a pixel or two must not move the ball relative to it.
        """
        side, C, roll = self.view
        d = np.full((len(es), 2), np.nan)
        got = [i for i, e in enumerate(es) if e["hoop"] is not None]
        if got:
            d[got] = [rim_px(es[i]["hoop"], side) for i in got]
            d -= cam.project(poses, C, roll, np.repeat(RIM[None], len(es), 0))
        usual = self.rim_shift()
        d[np.abs(d - usual).max(1) > 40] = np.nan
        t, ok = np.array([e["t"] for e in es]), ~np.isnan(d[:, 0])
        out = np.repeat(usual[None], len(es), 0)
        for i in range(len(es)):
            k = ok & (np.abs(t - t[i]) < 0.171)
            if k.sum() >= 2:
                out[i] = np.median(d[k], 0)
        return out

    # ---- release ---------------------------------------------------------
    def _free(self, e):
        """Is the ball clear of every player's body?"""
        x, y, r = e["ball"][:3]
        p = e["f"].boxes
        p = p[(p[:, 5] == PLAYER) & (p[:, 4] > 0.3)]
        inside = (x > p[:, 0]) & (x < p[:, 2]) & (y > p[:, 1] - 0.4 * r) & (y < p[:, 3])
        return not inside.any()

    def _watch_hands(self, e):
        """Set self.hint in the first frame or two after the ball leaves the hand."""
        p = self.spot.push(e["t"], e["ball"], e["shift"], e["f"].people)
        if self.hint and e["t"] - self.hint["t"] > 0.5:
            self.hint = None
        if p is None or p < self.spot.bar or self.live or self.hint or e["t"] < self.quiet_until:
            return
        if not any(g["hoop"] is not None for g in list(self.h)[-30:]):
            return
        if self.view is None or self.view[0] != self._side() or e["t"] - self.view_t > 2.5:
            if not self._solve_view():
                self.view = None
        dist = stand = None
        if self.view:
            self._catch_up()
            k = len(self.h) - 1
            es, feet, _ = self._track_back(k, self.spot.owner) if self.spot.owner is not None else ([], [], 0)
            if es:
                for g in self.h:
                    self._key(g)
                stand = self._stand(es, feet)
                dist = float(np.hypot(*stand))
        self.hint = dict(t=e["t"], dist=dist, p=usual(dist), box=self.spot.owner, feet=stand)
        self.hints.append(self.hint)

    def _look_for_release(self, e):
        if e["ball"] is None or not self._free(e):
            return
        run = []
        miss = 0
        for k in range(len(self.h) - 1, -1, -1):
            g = self.h[k]
            if e["t"] - g["t"] > 0.6 or miss > 0.11:
                break
            if g["ball"] is None:
                miss += self.h[min(k + 1, len(self.h) - 1)]["t"] - g["t"] or 0.017
                continue
            if not self._free(g):
                break
            miss = 0
            run.append(k)
        run = run[::-1]
        far, few = (NEAR, 3) if self.hint and e["t"] - self.hint["t"] < 0.2 else (FAR, 4)
        if len(run) < few or e["t"] - self.h[run[0]]["t"] < far - 1e-6:
            return
        P = np.array([self.h[k]["ball"][:2] - self.h[k]["shift"] for k in run])
        t = np.array([self.h[k]["t"] for k in run])
        vx, vy = np.polyfit(t - t[0], P, 1)[0]
        hoop = [g["hoop"] for g in list(self.h)[-30:] if g["hoop"] is not None]
        if not hoop:
            return
        # must be going up on screen, or already be high above the rim
        up = vy < -90
        high = P[:, 1].max() + e["shift"][1] < hoop[-1][1] - 60 and e["t"] - t[0] > 0.2
        if not up and not high:
            return
        hx = (hoop[-1][0] + hoop[-1][2]) / 2
        if vx * (hx - e["ball"][0]) < 0 and abs(hx - e["ball"][0]) > 120:
            return
        stale = self.view is None or self.view[0] != self._side() or e["t"] - self.view_t > 2.5
        if stale and not self._solve_view():
            self.view = None
            self.quiet_until = e["t"] + 0.05
            return
        self._catch_up()
        # the ball may still be in a raised hand when it clears the body, so also
        # try later starts
        for r in (run, run[2:], run[4:], run[7:], run[10:]) if up else ():
            if len(r) >= few and e["t"] - self.h[r[0]]["t"] >= far - 1e-6 and self._try_shot(e, r):
                return
        # or it was lost against the crowd and first seen some way up
        if len(run) >= 5:
            self._late_shot(e, run)

    def _shooters(self, k, reach=0.9):
        """Players near the ball at frame k as (mean ball distance, feet, box), best
        first. reach is how far from the ball they may stand, in heights."""
        ball = self.h[k]["ball"]
        b = self._players(self.h[k])
        if not len(b):
            return []
        tall = b[:, 3] - b[:, 1]
        gap = np.hypot(np.maximum(np.maximum(b[:, 0] - ball[0], ball[0] - b[:, 2]), 0),
                       np.maximum(np.maximum(b[:, 1] - ball[1], ball[1] - b[:, 3]), 0))
        out = []
        for i in np.where(gap < reach * tall)[0]:
            es, feet, far = self._track_back(k, b[i])
            if es:
                out.append((far, self._stand(es, feet), b[i]))
        return sorted(out, key=lambda c: c[0])

    def _stand(self, es, feet):
        """Where a tracked player took off from, on the court."""
        _, C, roll = self.view
        d = cam.rays(self._poses(es), roll, np.array(feet))
        g = C + d * (-C[2] / np.minimum(d[:, 2], -0.02))[:, None]
        # while in the air the feet look further away than they are, so use the
        # frames where they look closest to the camera
        depth = np.linalg.norm(g[:, :2] - C[:2], axis=1)
        near = depth <= np.quantile(depth, 0.35) + 1e-9
        return np.median(g[near, :2], axis=0)

    def _body(self, k, box, back=2.0):
        """The shooter's box from `back` seconds before frame k up to now."""
        def walk(js):
            b, last = box, self.h[k]
            for j in js:
                g = self.h[j]
                if abs(g["t"] - self.h[k]["t"]) > back or abs(g["t"] - last["t"]) > 0.25:
                    return
                c = self._players(g)
                if not len(c):
                    continue
                d = g["shift"] - last["shift"]          # the camera moved too
                iou = _iou(b[:4] + [*d, *d], c)
                if iou.max() > 0.35:
                    b, last = c[iou.argmax()], g
                    yield g["t"], b[:4].copy()

        return [*walk(range(k, -1, -1))][::-1] + [*walk(range(k + 1, len(self.h)))]

    def _track_back(self, k, box):
        """Follow one player back in time. Also returns how far the ball was
        from their chest and hands on average, in player heights."""
        es, feet, far, hands = [], [], [], []
        t0 = self.h[k]["t"]
        for j in range(k, max(k - 60, -1), -1):
            g = self.h[j]
            if g["q"] is None or t0 - g["t"] > 0.7:
                break
            c = self._players(g)
            iou = _iou(box, c) if len(c) else np.zeros(1)
            if iou.max() < 0.35:
                continue
            box = c[iou.argmax()]
            x, tall = (box[0] + box[2]) / 2, box[3] - box[1]
            es.append(g)
            feet.append([x, box[3] - 2])
            if g["ball"] is not None:
                dx, dy = g["ball"][0] - x, g["ball"][1] - (box[1] + 0.25 * tall)
                far.append(min(np.hypot(dx, 0.5 * dy) / tall, 1.0))
                if t0 - g["t"] < 0.45:
                    hands.append(self._reach(g, box))
        hands = [h for h in hands if h is not None]
        if len(hands) >= 3:             # the shooter's hands were on the ball
            return es, feet, float(np.median(hands))
        return es, feet, 0.3 + float(np.mean(far)) if far else 1.3

    @staticmethod
    def _reach(e, box):
        """From the ball to the nearer wrist of the player in box, in heights."""
        q = e["f"].people
        if q is None or not len(q):
            return None
        iou = _iou(box, q)
        if iou.max() < 0.4:
            return None
        w = q[iou.argmax()].reshape(-1)[5:].reshape(17, 3)[9:11]
        w = w[w[:, 2] > 0.3]
        if not len(w):
            return None
        d = np.hypot(*(w[:, :2] - e["ball"][:2]).T).min()
        return min(d / (box[3] - box[1]), 1.0)

    @staticmethod
    def _players(e):
        b = e["f"].boxes
        return b[(b[:, 5] == PLAYER) & (b[:, 4] > 0.3)]

    back_times = (0.1, 0.2, 0.3, 0.4)

    def _late_shot(self, e, run):
        """The release itself was missed: find who and when explains it best."""
        if any(self.h[k]["q"] is None for k in run):
            return
        for g in self.h:
            self._key(g)
        best = (np.inf,)
        for back in self.back_times:
            for _, feet, box in self._shooters(run[0], 0.9 + 4 * back):
                cost = self._try_shot(e, run, back, feet, box, dry=True)
                if cost and cost < best[0]:
                    best = cost, back, feet, box
        if best[0] < 40 + 4 * len(run):
            self._try_shot(e, run, *best[1:])

    replace_feet = True

    def _better_feet(self, e, run, feet, box, cost):
        """Another place the shooter may stand, if the flight fits it clearly better.

        A defender in front hides the feet or swaps places with the shooter. The ball
        as it leaves the hand gives a second opinion: it is then about 2.8 m up."""
        side, C, roll = self.view
        g = self.h[run[0]]
        d = cam.rays(self._poses([g]), roll, (g["ball"][:2] - self.rim_shift())[None])[0]
        hand = (C + d * (HAND - C[2]) / min(d[2], -0.02))[:2]
        tries = [hand, (feet + hand) / 2]
        es, ft, _ = self._track_back(run[0], box)
        k = [i for i, x in enumerate(es) if g["t"] - x["t"] < 0.3]
        if k:
            tries.append(self._stand([es[i] for i in k], [ft[i] for i in k]))
        costs = [self._try_shot(e, run, 0.0, f, box, dry=True) or np.inf for f in tries]
        i = int(np.argmin(costs))
        return tries[i] if costs[i] < cost - 5 and np.hypot(*(tries[i] - feet)) > 0.5 else None

    def _try_shot(self, e, run, back=0.0, feet=None, box=None, dry=False):
        side, C, roll = self.view
        if any(self.h[k]["q"] is None for k in run):
            return False
        for g in self.h:
            self._key(g)
        if feet is None:
            near, h = self._shooters(run[0])[:1], self.hint
            if h and (h["feet"] is None or abs(self.h[run[0]]["t"] - h["t"]) > 0.25):
                h = None
            if near:
                far, feet, box = near[0]
            # a defender can stand nearer to the ball. If this one's hands were never on
            # it, try the player who was seen letting go
            if h and (not near or far > 0.35 and np.hypot(*(feet - h["feet"])) > 0.5
                      and (self._try_shot(e, run, back, h["feet"], h["box"], dry=True) or np.inf)
                      < (self._try_shot(e, run, back, feet, box, dry=True) or np.inf)):
                feet, box = h["feet"], h["box"]
            if feet is None:
                return False
        dist = float(np.hypot(*feet))
        if not (0.25 if self.twos else 2.0) < dist < (30.0 if self.twos else 13.0):
            return False
        ref = np.array([*(feet * (1 - 0.25 / dist)), 2.65])
        es = [self.h[k] for k in run]
        poses = self._poses(es)
        t0 = es[0]["t"] - back
        fit = ShotFit(C, roll, ref, self.prior)
        uv = np.array([g["ball"][:2] for g in es]) - self.rim_shift()
        try:
            fit.update([g["t"] - t0 for g in es], poses, uv)
        except np.linalg.LinAlgError:
            return False
        land = fit.landing()[0]
        speed = np.linalg.norm(fit.x[3:6])
        if fit.rms * self.prior.px > 4.4 or np.abs(land).max() > 1.3 or not 4 < speed < 16 or fit.x[5] < 2:
            return False
        if dry:
            return fit.cost
        if self.replace_feet and not back and box is not None and dist < THREE:      # it pulls threes in
            other = self._better_feet(e, run, feet, box, fit.cost)
            if other is not None:
                return self._try_shot(e, run, 1e-9, other, box)
        # walk back to the frame where the path and the ball part ways
        k0 = run[0]
        for k in range(run[0] - 1, max(run[0] - 9, -1), -1):
            g = self.h[k]
            if g["ball"] is None or g["q"] is None:
                continue
            p = fit.at([g["t"] - t0])[0]
            if np.linalg.norm(cam.project(self._poses([g]), C, roll, p) + self.rim_shift()
                              - g["ball"][:2]) > 5:
                break
            k0 = k
        s = Shot(min(self.h[k0]["t"], t0), e["t"], side, dist, feet, ShotFit(C, roll, ref, self.prior))
        s.first = k0
        s.hint, self.hint = self.hint, None
        s.entries = [g for g in list(self.h)[k0:] if g["ball"] is not None and g["q"] is not None]
        s.body = self._body(run[0], box)
        try:
            self._refit(s, e)
        except np.linalg.LinAlgError:       # no arc fits it
            return False
        self.live = s
        self.shots.append(s)
        return True

    # ---- in flight -------------------------------------------------------
    def _follow(self, e):
        s = self.live
        prev = self.h[-2]
        self._next(prev, e, self.view[2])
        self._key(e)
        t = e["t"] - s.release
        if e["t"] > max(s.arrival + 1.2, (s.hop[-1]["t"] if s.hop else 0) + 0.7) or t > 6:
            s.over = True
            return
        if e["t"] > s.arrival - 0.6:
            s.rim.append((e["t"], e["hoop"], e["f"].of(BALL)))
        if e["t"] < s.arrival - 0.05:
            e["ball"] = self._on_path(s, e)
            if e["ball"] is not None:
                s.entries.append(e)
                try:
                    self._refit(s, e)
                except np.linalg.LinAlgError:
                    s.over = s.lost = True
            else:
                s.log.append({**s.log[-1], "t": e["t"], "stale": True})
                self._call(s, {**s.log[-1], "left": s.arrival - e["t"], "flown": t})
                if e["t"] - s.entries[-1]["t"] > 0.35:      # blocked, tipped or never a shot
                    s.over = s.lost = True
        else:
            self._after(s, e)

    def _on_path(self, s, e):
        """The ball sighting that continues this flight, if there is one."""
        b = e["f"].of(BALL)
        if not len(b):
            return None
        at = s.fit.at([e["t"] - s.release])[0]
        at = cam.project(self._poses([e]), self.view[1], self.view[2], at)[0] + s.shift
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                      (b[:, 2] - b[:, 0] + b[:, 3] - b[:, 1]) / 4, b[:, 4]], 1)
        d = np.linalg.norm(c[:, :2] - at, axis=1)
        gap = e["t"] - s.entries[-1]["t"]
        i = d.argmin()
        return c[i] if d[i] < 9 + 60 * gap else None

    def _refit(self, s, e):
        es = s.entries
        ts = np.array([g["t"] for g in es]) - s.release
        conf = np.array([g["ball"][3] for g in es])
        poses = self._poses(es)
        shifts = self.rim_shifts(es, poses)
        s.shift = shifts[-1]
        uv = np.array([g["ball"][:2] for g in es]) - shifts
        s.fit.update(ts, poses, uv, self.prior.px * np.where(conf < 0.3, 2.0, 1.0)
                     * np.where(ts < 0.05, 5.0, 1.0))      # fingertips may still be pushing
        s.track = ts, poses, uv, conf
        s.arrival = s.release + _rim_time(s.fit.x)
        row = row_of(s.fit, s.side, s.dist, e["t"] - s.release, len(es), self.sims, s.track)
        row["t"], p = e["t"], row["sim"]
        model = self._judge(s)[0]
        row["p"] = float(model(row)) if model else p
        s.log.append(row)
        self._call(s, row)

    def _judge(self, s):
        """The model and the bars for a shot from there."""
        return self.near if self.near and s.dist < THREE else (self.model, self.bar)

    def _call(self, s, row):
        """IN or OUT on every reading. The first is kept as the release call, and the
        call is locked for good once it is sure or the ball is nearly there."""
        if s.dist < (CLOSE if self.twos else THREE):
            return
        lo, hi = self._judge(s)[1]
        sure = row["p"] >= hi or row["p"] <= lo
        if self.selective:
            s.selective = True
            if s.passed or "lock" in s.calls:
                return
            lag = max(0., time.perf_counter() - self.capture_at) if self.capture_at is not None else 0.
            if row["left"] < max(0.15, lag + 0.05):
                s.passed = True
                return
            prev = s.log[-2] if len(s.log) >= 2 else None
            sure = bool(prev and not prev.get("stale") and not row.get("stale")
                        and 0 < row["t"] - prev["t"] <= 0.1 and
                        (max(prev["p"], row["p"]) <= 0.20 or min(prev["p"], row["p"]) >= 0.70))
        c = dict(call="IN" if row["p"] >= 0.5 else "OUT", p=row["p"], t=row["t"], after=row["flown"],
                 left=row["left"], sure=sure, at_release=self.at_release)
        if self.selective or self.twos:
            delay = max(0., time.perf_counter() - self.capture_at) if self.capture_at is not None else 0.
            c["net_lead"] = row["left"] - delay
            if self.twos and (getattr(s, "late", False) or c["net_lead"] <= 0):
                s.late = "lock" not in s.calls
                return
        s.calls.setdefault("release", c)
        if sure or self.at_release or (not self.selective and self.last is not None and c.get("net_lead", row["left"]) <= self.last):
            s.calls.setdefault("lock", c)

    def _after(self, s, e):
        """The ball is at the rim: follow each hop, and see if it drops through."""
        last = s.log[-1]
        row = {**last, "t": e["t"], "stale": True}
        s.log.append(row)
        if s.seen_made is not None:
            return
        if self.result and e["t"] > s.arrival + result.WAIT:
            seen = [(t - s.arrival, *q) for t, *q in s.rim if t > s.arrival - result.BEFORE]
            if e["t"] - s.arrival > result.last_up(seen) + result.WAIT:
                s.seen_made = self.result(seen)
                if s.seen_made is not None:
                    row["p"] = float(s.seen_made)
                    return
        if e["hoop"] is None:
            return
        x1, y1, x2, y2 = e["hoop"][:4]
        w, h = x2 - x1, y2 - y1
        e["ball"] = self._near_rim(s, e)
        if e["ball"] is None:
            return
        x, y = e["ball"][:2]
        x, y = (x - (x1 + x2) / 2) / w, (y - y1) / h        # in hoop boxes, y down
        if abs(x) > 2.6 or y > 1.0:
            return
        x, y = e["ball"][:2]
        side, C, roll = self.view
        if s.hop and len(s.hop) >= 3 and s.hop_fit is not None:
            # a sudden change of path is the next touch of the rim
            X = s.hop_fit.at([e["t"] - s.hop[0]["t"]])[0]
            if np.linalg.norm(cam.project(self._poses([e]), C, roll, X) + s.shift - [x, y]) > 0.28 * w:
                s.hop, s.hop_fit = [], None
                s.hops += 1
        s.hop.append(e)
        if len(s.hop) < 4:
            return
        try:
            f = ShotFit.bounce(C, roll, s.fit.axes, self.prior)
            f.update([g["t"] - s.hop[0]["t"] for g in s.hop], self._poses(s.hop),
                     np.array([g["ball"][:2] for g in s.hop]) - s.shift, iters=10)
            # fly on from where the ball is now
            dt = e["t"] - s.hop[0]["t"]
            now = f.x[5] - 9.8 * dt
        except np.linalg.LinAlgError:
            return
        s.hop_fit = f
        if f.rms * self.prior.px < 8 and (f.x[2] + f.x[5] * dt - 4.9 * dt * dt) > ph.RIM_Z + 0.05 or now > 0:
            row["p"], _ = f.probability(self.sims)
            row["hop"] = s.hops + 1
        if f.rms * self.prior.px > 12:
            s.hop, s.hop_fit = [e], None
            s.hops += 1

    @staticmethod
    def _near_rim(s, e):
        """The ball around the hoop, close to where it was last seen there."""
        x1, y1, x2, y2 = e["hoop"][:4]
        w, h = x2 - x1, y2 - y1
        b = e["f"].of(BALL, 0.1)
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2,
                      (b[:, 2] - b[:, 0] + b[:, 3] - b[:, 1]) / 4, b[:, 4]], 1)
        q = np.stack([(c[:, 0] - (x1 + x2) / 2) / w, (c[:, 1] - y1) / h], 1)
        t, last = s.at_rim or (s.arrival, np.array([0.0, 0.0]))
        d = np.linalg.norm(q - last, axis=1)
        ok = (np.abs(q[:, 0]) < 2.6) & (q[:, 1] < 3) & (d < 0.6 + 7 * abs(e["t"] - t))
        if not ok.any():
            return None
        i = np.where(ok)[0][np.argmax((c[:, 3] - 0.5 * d)[ok])]
        s.at_rim = e["t"], q[i]
        return c[i]


def usual(dist):
    """How often a three from this far goes in, from 19,360 tracked NBA threes."""
    d = 7.2 if dist is None else np.clip(dist, 6.4, 9.0)
    return float(1 / (1 + np.exp(-(LINE[0] + LINE[1] * (d - 7.5)))))


def row_of(fit, side, dist, flown, n, sims=300, track=None):
    """The forecast of one fit as plain numbers. track: times, poses, pixels, conf."""
    p, hit = fit.probability(sims)
    land, cov = fit.landing()
    court = fit.axes.T @ land
    row = dict(x=court[0], depth=court[1] * cam.world_sign(side), flown=flown, sim=p, hit=hit,
               along=land[0], across=land[1], sd_along=np.sqrt(max(cov[0, 0], 0)),
               sd_across=np.sqrt(max(cov[1, 1], 0)), dist=dist, rms=fit.rms, n=n,
               left=_rim_time(fit.x) - flown, off=float(fit.axes[0, 1]) * cam.world_sign(side),
               angle=np.degrees(np.arctan2(fit.x[5], np.hypot(*fit.x[3:5]))))
    g = glance(fit.C, fit.roll, *track) if track else None
    row["gx"], row["gt"] = (g[0] * cam.world_sign(side), g[1] - row["left"]) if g else (None, None)
    return row


def glance(C, roll, ts, poses, uv, conf, win=0.171):
    """Where the ball is heading straight from the last few pictures: metres to the
    right of the rim when it comes down to it, and how long that takes."""
    k = ts >= ts[-1] - win
    if k.sum() < 4:
        return None
    ts, poses, conf = ts[k] - ts[-1], poses[k], conf[k]
    size = np.linalg.norm(C - RIM) / np.exp(poses[:, 2])        # metres a pixel at the rim
    q = (uv[k] - cam.project(poses, C, roll, np.repeat(RIM[None], len(ts), 0))) * size[:, None]
    w = np.where(conf < 0.3, 0.5, 1.0)
    x, y = np.polyfit(ts, q[:, 0], 1, w=w), np.polyfit(ts, q[:, 1] - 4.5 * ts * ts, 1, w=w)
    d = y[0] ** 2 - 18 * y[1]
    if d < 0:
        return None
    t = float(np.clip((np.sqrt(d) - y[0]) / 9, 0, 1.5))
    return float(np.polyval(x, t)), t


def rim_px(box, side):
    """Rim centre inside a hoop box (box covers rim and net)."""
    x1, y1, x2, y2 = box[:4]
    return np.array([(x1 + x2) / 2 + RIM_AT[0] * (x2 - x1) * cam.world_sign(side),
                     y1 + RIM_AT[1] * (y2 - y1)])


RIM_AT = [-0.05, 0.22]     # measured with cameras solved from the floor alone


def _iou(a, b):
    x = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
    y = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    i = np.maximum(x, 0) * np.maximum(y, 0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i)


def _rim_time(x):
    """Seconds from release until the ball comes down to rim height."""
    return ph.fall_time(x[:3], x[3:6], x[6])
