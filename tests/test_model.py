from swish.model import Model

ROW = dict(sim=0.5, x=0.0, depth=0.0, along=0.0, across=0.0, left=0.3, off=0.2, sd_along=0.12,
           sd_across=0.05, angle=48.0, dist=7.5, rms=0.8, n=30, gx=0.0, gt=0.0)


def test_centre_beats_a_wide_miss():
    m = Model.load()
    assert m(ROW) > 0.5 > 0.2 > m({**ROW, "sim": 0.02, "x": 0.5, "gx": 0.5, "along": 0.5})


def test_stricter_levels_have_tighter_bars():
    b = Model.load().bars
    assert b["90"][0] <= b["80"][0] <= b["70"][0] < 0.5 < b["70"][1] <= b["80"][1] <= b["90"][1]
