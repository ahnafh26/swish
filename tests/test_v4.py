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


def test_v4_fusion_ignores_test_labels_and_teacher(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from v4 import BLOCKS,fit_base,base
    rng = np.random.default_rng(17)
    d = {k:rng.normal(size=(20,4)) for k in BLOCKS}
    d.update(y=np.arange(20)%2,player=np.array(["A"]*18+["B"]*2),
             teacher=rng.normal(size=(20,4)))
    train,test = np.arange(18),np.arange(18,20)
    z = base(fit_base(d,train),d,test)
    d["y"][test] = 1-d["y"][test]
    d["teacher"][test] = 1e6
    np.testing.assert_allclose(z,base(fit_base(d,train),d,test))
