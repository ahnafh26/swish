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
    assert c["attempts"] == 4 and c["tracks"] == 3
    assert c["unmatched_locks"] == c["unreported_lock"] == c["late"] == 1
    assert c["locks"] == c["right"] == 1
    assert result["median_lead"] == pytest.approx(.3)
    assert c["first"] == 3 and c["first_right"] == 0
    with pytest.raises(ValueError):
        score(labels, {"shots":[]})
