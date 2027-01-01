import pytest

from swish.engine import Engine, Shot


def feed(engine, shot, p, t, left=.4):
    row = dict(p=p, t=t, flown=t, left=left)
    shot.log.append(row)
    engine._call(shot, row)


@pytest.mark.parametrize("p,expected", [(.8, "IN"), (.2, "OUT")])
def test_confirmation(p, expected):
    e = Engine(selective=True)
    s = Shot(0, 0, "left", 7, None, None)
    for at, prob in [(0, p), (.2, p), (.23, 1-p), (.26, p)]:
        feed(e, s, prob, at)
        assert "lock" not in s.calls
    feed(e, s, p, .29)
    feed(e, s, 1-p, .32, .09)
    assert s.calls["lock"]["call"] == expected
    assert s.calls["lock"]["t"] == .29
    assert not s.passed


def test_pass_is_final():
    e = Engine(selective=True)
    s = Shot(0, 0, "left", 7, None, None)
    for t, left in enumerate([.31, .14, .22, .21]):
        feed(e, s, .9, t / 30, left)
    assert s.passed and "lock" not in s.calls
    with pytest.raises(ValueError):
        Engine(selective=True, twos=True)


def test_lag_and_repeated_measurements_cannot_confirm(monkeypatch):
    e = Engine(selective=True)
    s = Shot(0, 0, "left", 7, None, None)
    feed(e, s, .8, .1)
    s.log[-1]["stale"] = True
    feed(e, s, .8, .13)
    assert "lock" not in s.calls
    monkeypatch.setattr("swish.engine.time.perf_counter", lambda: 10.)
    e.capture_at = 9.63
    feed(e, s, .8, .16)
    assert s.passed and "lock" not in s.calls
