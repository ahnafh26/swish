from pathlib import Path
import numpy as np
import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))


def test_direction_preserves_speed(scripts):
    from v6_precision import perturb
    v = np.array([[-5.,1.,6.],[1.,4.,7.]])
    for k in ("azimuth","elevation"):
        np.testing.assert_allclose(np.linalg.norm(perturb(v,k,1),axis=1),np.linalg.norm(v,axis=1))
    np.testing.assert_allclose(np.linalg.norm(perturb(v,"speed",.1),axis=1),np.linalg.norm(v,axis=1)+.1)


def test_camera_resets_on_change(scripts):
    from v6_camera import prior
    old = [np.zeros(4)]*3
    np.testing.assert_allclose(prior(old,np.ones(4)),.5)
    np.testing.assert_allclose(prior(old,np.full(4,10.)),10.)


def test_replay(scripts):
    from v6_replay import align
    np.testing.assert_array_equal(align([(10,20),(30,50)],3),[[10,30],[15,40],[20,50]])
    with pytest.raises(ValueError):
        align([(5,1)])
