import numpy as np

from swish import physics as ph


def shots(offsets, angle=50.0, dist=7.2):
    k = len(offsets)
    p0 = np.tile([dist, 0.0, 2.3], (k, 1))
    tgt = np.stack([np.asarray(offsets, float), np.zeros(k), np.full(k, ph.RIM_Z)], 1)
    return p0, ph.aim(p0, tgt, angle)


def test_centre_shot_is_a_swish():
    r = ph.simulate(*shots([0.0]))
    assert r["made"][0] and not r["hit"][0]
    assert np.abs(r["cross"][0]).max() < 0.03


def test_airball_misses_everything():
    r = ph.simulate(*shots([0.9]))
    assert not r["made"][0] and not r["hit"][0]


def test_slightly_long_and_short_hit_the_rim():
    assert ph.simulate(*shots([0.2, 0.25]))["hit"].all()


def test_bounce_loses_energy():
    p = np.array([[ph.RIM_R + 0.01, 0, ph.RIM_Z + 0.1]])
    v = np.array([[0.0, 0, -4.0]])
    _, w, hit = ph.contacts(p, v, np.array([0.6]), np.array([0.2]))
    assert hit[0] and np.linalg.norm(w) < 4.0


def test_flight_runs_backwards():
    p0, v0 = shots([0.0])
    p, v = p0.copy(), v0.copy()
    for _ in range(30):
        p, v = ph.step(p, v, 1 / 60)
    assert np.abs(ph.flight(p0, v0, [0.5])[:, 0] - p).max() < 1e-6
    assert np.abs(ph.flight(p, v, [-0.5])[:, 0] - p0).max() < 0.01
