import numpy as np


def test_v4_motion_excludes_future(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v4_inputs import motion
    z = dict(t=np.arange(7)/30,release=5/30,ball_frame=np.arange(7),
             ball=np.array([[5,i,15,i+10,.9,0] for i in range(7)]))
    before = motion(z)
    z["ball"][-1,:4] += 100
    np.testing.assert_array_equal(before,motion(z))
    z["ball"][-2,:4] += 10
    assert not np.array_equal(before,motion(z))
