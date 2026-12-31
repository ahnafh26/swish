"""The predictor on simulated broadcast shots with known answers."""
import numpy as np

from swish import camera as cam
from swish import physics as ph
from swish.predict import ShotFit

C = np.array([12.0, -25.0, 10.0])


def shot(offset, noise=1.5, seed=0, start=(6.5, 3.0, 2.4)):
    rng = np.random.default_rng(seed)
    p0 = np.array([start])
    u = -p0[0, :2] / np.hypot(*p0[0, :2])
    v0 = ph.aim(p0, [[*(u * offset), ph.RIM_Z]], 50.0)
    ts = np.arange(0, 1.1, 1 / 60)
    pos = ph.flight(p0, v0, ts)[0]
    pan, tilt = cam.look_at(C, [4, 0, 2])
    poses = np.repeat([[pan, tilt, np.log(1450)]], len(ts), 0)
    uv = cam.project(poses, C, 0.0, pos) + rng.normal(0, noise, (len(ts), 2))
    made = ph.simulate(p0, v0)["made"][0]
    ref = p0[0] + rng.normal(0, 0.15, 3)
    return ts, poses, uv, ref, made


def prob(s, n):
    ts, poses, uv, ref, _ = s
    return ShotFit(C, 0.0, ref).update(ts[:n], poses[:n], uv[:n]).probability(200)[0]


def test_unsure_at_release_and_sure_late():
    good, bad = shot(0.0), shot(-0.55)
    assert good[4] and not bad[4]
    assert 0.1 < prob(good, 1) < 0.9
    assert 0.1 < prob(bad, 1) < 0.9
    # one camera hardly sees depth, so a perfect shot never reaches 100%
    assert prob(good, 55) > max(0.5, prob(good, 1) + 0.15)
    assert prob(bad, 55) < 0.1


def test_landing_error_shrinks():
    sds = []
    for n in (6, 20, 50):
        ts, poses, uv, ref, _ = shot(0.1, seed=3)
        f = ShotFit(C, 0.0, ref).update(ts[:n], poses[:n], uv[:n])
        sds.append(np.sqrt(np.trace(f.landing()[1])))
    assert sds[0] > sds[1] > sds[2]


def test_one_bad_detection_does_not_flip_it():
    s = shot(0.0)
    s[2][20] += 60
    assert abs(prob(s, 55) - prob(shot(0.0), 55)) < 0.1
