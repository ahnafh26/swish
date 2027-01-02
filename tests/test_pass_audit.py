from scripts.pass_audit import flags


def test_only_fresh_observations_through_lock():
    x = dict(calls={"lock": {"t": 1}}, rows=[])
    assert flags(x) == (False, False, False)
    x["rows"] = [dict(t=1, n=6, rms=2, angle=34, across=0), dict(t=1.1, n=5, rms=2, angle=50, across=-2),
                 dict(t=1, stale=True), dict(t=.9, angle=45, across=2)]
    assert flags(x) == (True, False, False)
    x["calls"]["lock"]["t"] = 1.1
    assert flags(x) == (False, True, True)

