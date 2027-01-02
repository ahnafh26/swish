import numpy as np

from swish.vision import Frame, PLAYER


def test_occlusion_exception_needs_recent_release_and_clear_torso(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from raised_arms import RaisedArms

    engine = RaisedArms()
    box = [50, 100, 120, 300, .9, PLAYER]
    e = dict(t=1., ball=(85, 118, 6, .9), f=Frame(1., np.array([box])))
    assert not engine._free(e)
    engine.hint = {"t": .7}
    assert not engine._free(e)
    engine.hint = {"t": .93}
    assert engine._free(e)
    e["f"] = Frame(1., np.array([box, [40, 30, 125, 190, .8, PLAYER]]))
    assert not engine._free(e)
