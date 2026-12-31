"""The hands: a ball that stays in them, and one that leaves."""
import numpy as np

from swish.release import Release


def watch(leaves):
    spot, out = Release.load(), []
    for i in range(30):
        t = i / 30
        gone = max(0.0, t - 0.6) if leaves else 0.0
        wrist = 300 - 60 * min(t, 0.6) / 0.6
        joints = np.tile([640.0, 330.0, 0.9], (17, 1))
        joints[5:7, 1] = 270
        joints[9:11, 1] = wrist
        body = np.concatenate([[600, 240, 680, 440, 0.9], joints.ravel()])
        ball = np.array([645.0 + 200 * gone, wrist - 16 - 620 * gone])
        out.append((t, spot.push(t, ball, np.zeros(2), body[None])))
    return [t for t, p in out if p is not None and p > spot.bar]


def test_release_is_seen_within_three_frames():
    t = watch(True)
    assert t and 0.6 <= t[0] <= 0.71


def test_a_held_ball_is_no_release():
    assert not watch(False)


def test_nobody_in_sight():
    assert Release.load().push(0.0, np.zeros(2), np.zeros(2), None) is None
