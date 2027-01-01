import pytest
from scripts.v3_metrics import metrics


def test_all_out():
    m = metrics([0, 0, 0, 1], [.25]*4)
    assert m["accuracy"] == m["always_out"] == .75
    assert m["balanced_accuracy"] == m["auc"] == .5
    assert m["in_calls"] == m["make_recall"] == 0


def test_scores():
    assert metrics([0, 1], [0, 1])["brier"] == 0
    with pytest.raises(ValueError):
        metrics([0, 1], [0, float("nan")])
