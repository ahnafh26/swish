import pytest

from scripts.score_game import match, score


def test_pairing_prioritizes_coverage_then_time_error():
    assert match([1., 1.3], [.8, 1.1]) == {0: 0, 1: 1}
    assert match([1.], [.8, 1.01]) == {0: 1}
    assert match([1.], [1.26]) == {}


def test_late_duplicate_missed_and_unreported():
    labels = [dict(id=i, kind="three", eligible="1", release=i, rim=i+1, result="IN")
              for i in (1, 3, 5, 7)]
    def shot(t, reported):
        return dict(release=100+t, first={"call":"OUT"}, first_reported=100+t+.1,
                    lock={"call":"IN"}, lock_reported=reported)
    log = dict(video_origin=100, shots=[shot(1,101.7), shot(1.1,101.6),
                                       shot(3,104), shot(5,None)])
    result = score(labels, log)
    c = result["counts"]
    assert result["unmatched"] == [dict(release=1.1, call="IN", reported=True)]
    assert c["attempts"] == 4 and c["tracks"] == 3
    assert c["unmatched_locks"] == c["unreported_lock"] == c["late"] == 1
    assert c["locks"] == c["right"] == 1
    assert result["median_lead"] == pytest.approx(.3)
    assert c["first"] == 3 and c["first_right"] == 0
    with pytest.raises(ValueError):
        score(labels, {"shots":[]})


def test_excluded_play_does_not_inflate_coverage():
    labels = [dict(id="dunk", kind="dunk", eligible="0", release=2, rim=2.4, result="IN")]
    log = dict(video_origin=100, shots=[dict(release=102, lock={"call":"IN"}, lock_reported=102.1)])
    result = score(labels, log)
    assert result["counts"]["excluded_locks"] == 1
    assert result["counts"]["attempts"] == result["counts"]["right"] == 0


def test_replay_clock_preserves_nonzero_start(monkeypatch):
    from swish.live import playing
    monkeypatch.setattr("swish.live.time.perf_counter", lambda: 100.)
    monkeypatch.setattr("swish.live.time.sleep", lambda delay: None)
    origin = []
    frames = list(playing([(2., None), (3., None)], origin))
    assert [t-origin[0] for t, _ in frames] == [2., 3.]


def test_partial_annotation_uses_only_this_interval():
    label = dict(id="a", kind="three", eligible="1", release=2, rim=3, result="IN")
    log = dict(video_origin=100, shots=[
        dict(release=t, lock={"call":"IN"}, lock_reported=t+.8) for t in [105, 112, 114]])
    out = score([label], log, start=10, duration=4)
    assert out["counts"]["right"] == 1
    assert out["counts"]["unmatched_locks"] == 0
    assert out["median_lead"] == pytest.approx(.2)
    with pytest.raises(ValueError):
        score([label, label], log)
    with pytest.raises(ValueError):
        score([label], log, duration=1)


def test_suppressed_late_is_not_a_reported_call():
    label = dict(id="a", kind="three", eligible="1", release=2, rim=3, result="IN")
    log = dict(video_origin=100, shots=[dict(release=102, late=True)])
    counts = score([label], log)["counts"]
    assert counts["suppressed_late"] == 1
    assert counts["locks"] == counts["late"] == 0
