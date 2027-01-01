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


def test_anchor_ignores_future_and_stale_detections(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_native import center
    z = dict(release=1., t=np.array([.8, 1., 1.01]), ball_frame=np.arange(3),
             ball=np.array([[0,0,10,10,1,0],[20,20,30,30,.3,0],[50,50,60,60,1,0]]))
    assert np.array_equal(center(z), [25,25])
    z["ball"][1,4] = 0
    assert center(z) is None
