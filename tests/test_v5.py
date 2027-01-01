import numpy as np
import pytest
from pathlib import Path


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))


def test_decision(scripts):
    from v5_gate import decision
    assert decision(.8,.8)=="IN"
    assert decision(.2,.8)=="OUT"
    assert decision(.2,.4)=="PASS"
    assert decision(.55,.95)=="PASS"
    with pytest.raises(ValueError):
        decision(float("nan"),.8)


def test_view_excludes_later_ball_and_hoop(scripts):
    from v5_quality import geometry
    z = dict(t=np.array([0.,.03]),release=0.,ball_frame=np.array([0,0,1,1]),
             ball=np.array([[20,10,40,30,.85,0],[400,20,430,50,.8,1]]*2))
    patch = np.zeros((32,32),np.uint8)
    before = geometry(z,patch)
    z["ball"][2:,:4] += 300
    np.testing.assert_array_equal(before,geometry(z,patch))


def test_unseen_view_falls_back(scripts):
    from v5 import train,experts
    from v4 import BLOCKS
    rng = np.random.default_rng(7)
    d = {k:rng.normal(size=(80,4)) for k in (*BLOCKS,"recover","teacher")}
    d.update(y=np.arange(80)%2,player=np.array(["A"]*80),quality=np.ones((80,6)))
    d["quality"][-1,-1] = 30
    a = train(d,np.arange(79))
    z = experts(a,d,np.array([79]))
    assert z[0,14]==z[0,15]
