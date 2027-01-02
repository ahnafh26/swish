from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from bridge_release import rising_run
    return rising_run


def history():
    return [dict(t=t, ball=np.array([100+200*t, 400-300*t]) if i != 2 else None,
                 shift=np.zeros(2), hoop=[520,100,580,120])
            for i, t in enumerate((0, .04, .08, .16, .21))]


def test_observed_only(bridge):
    h = history()
    assert bridge(h, {"t": 0}) == [0, 1, 3, 4]
    assert not bridge(h[:-1], {"t": 0})
    assert not bridge(h, None)
    assert not bridge(h, {"t": -.2})
    assert not bridge(h, {"t": .3})


def test_reject_away_or_pan(bridge):
    h = history()
    h[-1]["hoop"] = [-10, 0, 10, 20]
    assert not bridge(h, {"t": 0})
    h = history()
    for e in h:
        e["shift"] = np.array([200., -300.])*e["t"]
    assert not bridge(h, {"t": 0})


def test_moving_stance_monitors_direction(bridge, monkeypatch):
    from bridge_release import Engine, MovingShooter
    # Isolate the temporal selection from camera calibration.
    monkeypatch.setattr(Engine, "_stand", lambda self, es, feet: np.array(feet[-1]))
    engine = MovingShooter()
    entries = [{"t": 1-k/20} for k in range(12)]
    close, far = [3., 0.], [5., 0.]
    assert np.allclose(engine._stand(entries, [close]*8 + [far]*4), close)
    assert np.allclose(engine._stand(entries, [far]*8 + [close]*4), close)
    assert np.allclose(engine._stand(entries, [[4., 0.]]*8 + [far]*4), far)


def test_hand_origin_only_retries_rejected_recent_releases(bridge, monkeypatch):
    from bridge_release import Engine, HandOrigin
    from swish.engine import cam
    engine = HandOrigin()
    engine.h = [dict(t=0., q=True, ball=np.array([10., 12.])) for _ in range(4)]
    engine.view = ("left", np.array([0., 0., 8.]), 0.)
    engine.hint = dict(t=-.18, box=np.ones(4))
    monkeypatch.setattr(engine, "rim_shift", lambda: np.zeros(2))
    monkeypatch.setattr(engine, "_poses", lambda es: None)
    monkeypatch.setattr(cam, "rays", lambda *args: np.array([[1., 0., -1.]]))
    def fit(self, e, run, back, feet, box, dry=False):
        return feet is not None and np.allclose(feet, [5.2, 0.])
    monkeypatch.setattr(Engine, "_try_shot", fit)
    assert not engine._try_shot({}, range(4))
    engine.hint["t"] = 0.
    assert engine._try_shot({}, range(4))
    assert not engine._try_shot({}, range(4), dry=True)
