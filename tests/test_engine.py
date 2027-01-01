"""The whole caller on a made-up broadcast: panning camera, dribble, jump shot."""
import numpy as np
import pytest

from swish import camera as cam
from swish import lines
from swish import physics as ph
from swish.engine import Engine, RIM
from swish.vision import BALL, HOOP, PLAYER, Frame


def broadcast(side="left", offset=0.0, fps=30, seed=0):
    rng = np.random.default_rng(seed)
    s = cam.world_sign(side)
    C, roll = np.array([12.0, -s * 30.0, 10.0]), 0.0
    feet = np.array([6.0, -3.5])
    p0 = np.array([[*(feet * 0.96), 2.6]])
    u = -feet / np.hypot(*feet)
    v0 = ph.aim(p0, [[*(u * offset), ph.RIM_Z]], 50.0)
    t0 = 3.0
    far = rng.uniform([-10, 0, 0], [25, 1, 8], (400, 3))
    far[:, 1] = s * 14
    out, prev = [], None
    for i in range(int(4.6 * fps)):
        t = i / fps
        pan, tilt = cam.look_at(C, [6 - 0.7 * t, 0, 1.6])
        pose = np.array([[pan, tilt, np.log(1750 + 25 * t)]])

        def px(X):
            X = np.atleast_2d(X)
            return cam.project(np.repeat(pose, len(X), 0), C, roll, X)

        boxes = []
        jump = max(0.0, 0.5 - 12 * (t - t0 + 0.02) ** 2)
        top, bot = px([*feet, 2.45 + jump])[0], px([*feet, jump])[0]
        boxes.append([top[0] - 28, top[1], top[0] + 28, bot[1], 0.9, PLAYER])
        if t < t0:
            b = np.array([*(feet * 0.96), 1.1 if t < t0 - 0.4 else 1.1 + 1.5 * (t - t0 + 0.4) / 0.4])
        else:
            b = ph.flight(p0, v0, [t - t0])[0, 0]
        x, y = px(b)[0] + rng.normal(0, 1.0, 2)
        if b[2] > 1.0:
            boxes.append([x - 13, y - 13, x + 13, y + 13, 0.8, BALL])
        x, y = px(RIM)[0]
        w, h = 52, 56
        boxes.append([x - w / 2, y - 0.25 * h, x + w / 2, y + 0.75 * h, 0.9, HOOP])
        now = px(far)
        f = Frame(t, np.array(boxes, float))
        if prev is not None:
            ok = (prev > 0).all(1) & (prev < [cam.W, cam.H]).all(1)
            f.flow = (prev[ok], now[ok] + rng.normal(0, 0.08, now[ok].shape))
        if i % 5 == 0:
            X = np.c_[lines.PTS, np.zeros(len(lines.PTS))]
            q = px(X)
            d = px(np.c_[lines.PTS + 0.05 * lines.DIRS, np.zeros(len(X))]) - q
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            nrm = np.stack([-d[:, 1], d[:, 0]], 1)
            ok = (q > 5).all(1) & (q < [cam.W - 5, cam.H - 5]).all(1)
            q = q + nrm * rng.normal(0, 0.7, (len(q), 1))
            f.lines = lines.PTS[ok], q[ok], nrm[ok], side
        prev = now
        out.append(f)
    return out, t0, np.hypot(*feet)


@pytest.mark.parametrize("side", ["left", "right"])
def test_finds_one_shot_and_its_release(side):
    fr, t0, dist = broadcast(side)
    e = Engine(sims=150)
    for f in fr:
        e.feed(f)
    assert len(e.shots) == 1
    s = e.shots[0]
    assert s.side == side
    assert abs(s.release - t0) < 0.1
    assert 0 <= s.seen - t0 < 0.4
    assert abs(s.dist - dist) < 0.6


def test_bad_miss_is_called_a_miss_in_flight():
    late = []
    for off in (0.0, -0.7):
        e = Engine(sims=150)
        for f in broadcast(offset=off)[0]:
            e.feed(f)
        late.append([r for r in e.shots[0].log if "stale" not in r][-1]["p"])
    assert late[1] < 0.15 < late[0] - 0.15


def test_never_looks_ahead():
    fr, _, _ = broadcast()
    a, b = Engine(sims=100), Engine(sims=100)
    for f in fr:
        a.feed(f)
    for f in fr[:110]:
        b.feed(f)
    n = len(b.shots[0].log)
    assert n > 5
    assert [r["p"] for r in a.shots[0].log[:n]] == [r["p"] for r in b.shots[0].log]


def test_remembers_where_the_camera_stands():
    fr, t0, _ = broadcast("right")
    court = [f.lines for f in fr if f.lines is not None]
    for f in fr:                    # the floor is readable only once, too little to find the camera
        f.lines = None
    fr[70].lines = court[0]
    blind, knows = Engine(sims=50), Engine(sims=50)
    knows.spots.extend([("left", np.array([12.0, -30.0, 10.0]), 0.0)] * 2)      # the same place seen from the other rim
    knows.spots.append(("right", np.array([2 * 12.73 - 12.0, 30.0, 10.0]), 0.0))
    for f in fr:
        blind.feed(f)
        knows.feed(f)
    assert not blind.shots
    assert len(knows.shots) == 1 and abs(knows.shots[0].release - t0) < 0.15
