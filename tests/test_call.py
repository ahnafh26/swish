from types import SimpleNamespace

from swish.engine import LAST, Engine


def rows(ps, start=1.2, step=0.1):
    return [dict(p=p, t=k * step, flown=k * step, left=start - k * step) for k, p in enumerate(ps)]


def calls(ps, dist=7.5, **kw):
    e, s = Engine(bar=(0.2, 0.8), **kw), SimpleNamespace(calls={}, dist=dist)
    for r in rows(ps):
        e._call(s, r)
    return s.calls


def test_first_read_is_a_side():
    c = calls([0.45, 0.55])
    assert c["release"]["call"] == "OUT" and "lock" not in c


def test_locks_when_sure_and_never_changes():
    c = calls([0.5, 0.85, 0.1, 0.1])
    assert c["lock"]["call"] == "IN" and c["lock"]["sure"] and c["lock"]["after"] == 0.1


def test_every_shot_is_locked_before_the_rim():
    c = calls([0.55] * 12)
    assert c["lock"]["call"] == "IN" and not c["lock"]["sure"]
    assert abs(c["lock"]["left"] - LAST) < 0.05


def test_at_release_locks_the_first_read_for_good():
    c = calls([0.45, 0.6, 0.95], at_release=True)
    assert c["lock"] == c["release"] and c["lock"]["call"] == "OUT"


def test_can_wait_for_ever():
    assert "lock" not in calls([0.55] * 12, last=None)


def test_twos_are_not_called():
    assert not calls([0.5, 0.9, 0.9], dist=4.5)
    assert calls([0.5, 0.9, 0.9], dist=4.5, twos=True)["lock"]["call"] == "IN"


def test_short_attempts_receive_a_first_read_and_lock():
    for distance in (2.1, 5.8, 7.2):
        c = calls([.55] * 12, dist=distance, twos=True)
        assert c["release"]["call"] == c["lock"]["call"] == "IN"


def test_shots_at_the_rim_are_followed_but_not_called():
    assert not calls([.9] * 12, dist=1.5, twos=True)


def test_late_frames_never_create_a_prediction(monkeypatch):
    engine = Engine(twos=True)
    engine.capture_at = 9.5
    monkeypatch.setattr("swish.engine.time.perf_counter", lambda: 10.)
    s = SimpleNamespace(calls={}, dist=4.)
    for row in rows([.8, .9], start=.4):
        engine._call(s, row)
    assert s.late and not s.calls


def test_range_report_counts_unlocked_attempts_separately():
    from live import range_report
    shots = [SimpleNamespace(dist=d, calls=calls([.8], dist=d, twos=True),
                             lost=False, seen_made=None) for d in (1.5, 4., 7.)]
    shots[1].calls.clear()
    summary = range_report(shots)
    assert summary["at the rim"]["tracked"] == 1 and summary["at the rim"]["calls"] == 0
    assert summary["mid-range"]["tracked"] == 1
    assert summary["mid-range"]["calls"] == 0
    assert summary["three-range"]["calls"] == 1


def test_nearer_shots_can_have_their_own_model():
    near = (None, (0.4, 0.6))
    assert calls([.65], dist=4., twos=True, near=near)["lock"]["sure"]
    assert "lock" not in calls([.65], dist=7.5, twos=True, near=near)
