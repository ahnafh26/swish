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
