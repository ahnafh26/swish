from scripts.audit_twos import classify


def test_missing_attempts_are_preserved():
    assert classify(None) == "missing_cache"
    assert classify(dict(err=None, tracks=[])) == "no_track"
    row = dict(err=None, tracks=[{}], make=1, late=False)
    assert classify(row) == "wrong_range"
    row["calls"] = {"release": {"call": "OUT"}}
    assert classify(row) == "first_only"
    row["calls"]["lock"] = {"call": "IN"}
    assert classify(row) == "right"
    row["make"] = 0
    assert classify(row) == "wrong"
