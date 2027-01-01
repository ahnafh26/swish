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


def test_release_crossing(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_timing import crossing
    assert crossing([0,.03,.06],[.1,.12,.2]) == pytest.approx(.045)
    assert crossing([0,.03,.2],[.1,.12,.2]) is None
    assert crossing([0,.03,.06],[.2,.12,.2]) is None


def test_teacher_rejects_game_overlap(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_distill import teach
    with pytest.raises(AssertionError):
        teach(None,None,np.array(["same","same"]),[0],[1])


def test_displacement_ignores_future(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_displacement import displacement
    z = dict(release=1., t=np.array([1-2/30,1.,1.001]), ball_frame=np.arange(3),
             ball=np.array([[0,30,10,40,.8,0],[0,10,10,20,.3,0],[0,0,10,10,1,0]]))
    assert displacement(z) == 20
    z["ball"][1,4] = 0
    assert np.isnan(displacement(z))


def test_window_cutoffs(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_windows import window
    x = np.arange(-16,12)[None,:]
    for name,end in zip(["original","shift0","shift50","shift100","shift150"],[0,2,5,8,11]):
        assert np.array_equal(window(x,name)[0],np.arange(end-16,end+1))
    with pytest.raises(ValueError):
        window(x[:,:-1],"original")


def test_inverse_launch():
    import numpy as np
    from scripts.v3_launch import launch, ph
    a = np.array([[7.,2.65,0.,48.,.12,.04],[8.,2.65,np.pi/2,51.,-.08,.1]])
    start,v = launch(a)
    land = ph.crossing(start,v,np.full(2,ph.LIFT),h=1/60)
    np.testing.assert_allclose(land,[[-.12,-.04],[.1,.08]],atol=.001)


def test_radial_edges(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_edges import edge
    y,x = np.mgrid[:80,:80]
    a = np.clip(127+120*(11-np.hypot(x-41.2,y-39.4)),0,255).astype("uint8")
    rgb = np.repeat(a[:,:,None],3,2)
    np.testing.assert_allclose(edge(rgb,[40,40],11),[1.2,-.6,11],atol=.2)
    assert np.isnan(edge(np.zeros_like(rgb),[40,40],11)).all()


def test_simulated_cutoff_is_prefix_only(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_sim_transfer import features, design, T
    from v3_synthetic import generate
    ref,C,pose,uv,*_ = generate(np.random.default_rng(99),5,T,np.zeros((2,2)))
    roll = np.zeros(5)
    before = features(ref,C,pose,uv,roll)
    uv[:,4:] += 100
    pose[:,4:,0] += .2
    after = features(ref,C,pose,uv,roll)
    np.testing.assert_array_equal(design(before,4),design(after,4))
    assert not np.array_equal(design(before,7),design(after,7))


def test_flight_history_does_not_round_up(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_history import prefix
    shot = {"rows":[{"flown":.133},{"flown":.20000000001},{"flown":.233}]}
    assert prefix(shot,.1) == []
    assert prefix(shot,.2) == shot["rows"][:2]


def test_pulse_pair_requires_clock_location_and_unique_rise(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_match import match
    t = np.arange(6)*.2
    a = np.column_stack([np.ones(6),300-t,t,17+20*t,2-t,[7,10,13,15,16,15]])
    assert match(a,1,300,-2,22)
    assert match(a,1,310,-2,22) is None
    assert match(a,1,300,12,22) is None
    assert match(np.vstack([a,a]),1,300,-2,22) is None


def test_synthetic_streak_encoding(monkeypatch):
    import numpy as np
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v3_blur import render
    images,labels = render(np.random.default_rng(4),8)
    assert images.shape == (8,40,40)
    np.testing.assert_allclose(np.linalg.norm(labels[:,1:],axis=1),labels[:,0],rtol=1e-6)
