import numpy as np
import pytest

from swish import camera as cam
from swish.court import side_points


@pytest.mark.parametrize("side", ["left", "right"])
def test_recovers_a_known_camera(side):
    rng = np.random.default_rng(0)
    s = cam.world_sign(side)
    C, roll = np.array([12.5, -s * 29.0, 10.5]), 0.004
    pts = np.array(list(side_points(side).values()))
    pts = np.vstack([pts, [[0, 0, 3.048]]])
    obs, true = [], []
    for k in range(5):
        pan, tilt = cam.look_at(C, [4 + 0.6 * k, 0, 1.0])
        pose = np.array([pan, tilt, np.log(1800 + 40 * k)])
        uv = cam.project(np.repeat(pose[None], len(pts), 0), C, roll, pts)
        ok = (uv > 0).all(1) & (uv < [cam.W, cam.H]).all(1)
        assert ok.sum() > 6
        X, U = np.repeat(pts[ok], 2, 0), np.repeat(uv[ok] + rng.normal(0, 0.7, (ok.sum(), 2)), 2, 0)
        obs.append((X, U, np.tile(np.eye(2), (ok.sum(), 1)), np.ones(len(X))))
        true.append(pose)
    C1, roll1, poses, err = cam.solve_clip(obs, side)
    assert err < 2
    # what matters is where things land in the picture, also off the floor
    test = np.array([[3.0, 1.0, 5.0]])
    for a, b in zip(poses, true):
        assert np.linalg.norm(cam.project(a[None], C1, roll1, test)
                              - cam.project(b[None], C, roll, test)) < 4


def test_left_hoop_is_on_the_left():
    for side, less in (("left", True), ("right", False)):
        s = cam.world_sign(side)
        C = np.array([11.0, -s * 25.0, 9.0])
        pan, tilt = cam.look_at(C, [5, 0, 0])
        p = np.array([[pan, tilt, np.log(1500)]])
        rim = cam.project(p, C, 0, np.array([[0, 0, 3.0]]))[0]
        mid = cam.project(p, C, 0, np.array([[8, 0, 0.0]]))[0]
        assert (rim[0] < mid[0]) == less and rim[1] < mid[1]


def test_move_follows_pan_and_zoom():
    rng = np.random.default_rng(1)
    a = rng.uniform([0, 0], [cam.W, cam.H], (80, 2))
    p0, p1 = np.array([0.1, 0.3, 7.3]), np.array([0.103, 0.2985, 7.306])
    d = cam.rays(np.repeat(p0[None], 80, 0), 0.0, a)
    b = cam.project(np.repeat(p1[None], 80, 0), np.zeros(3), 0.0, d * 30)
    b += rng.normal(0, 0.1, b.shape)
    b[:15] += 9      # players moving
    assert np.abs(cam.move(p0, a, b, 0.0) - p1).max() < 3e-4
