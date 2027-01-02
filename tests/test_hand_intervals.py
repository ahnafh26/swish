import numpy as np
import pytest

from scripts.hand_intervals import intervals


def test_game_is_resampled_as_a_unit():
    row = dict(game="a", old_first=0, new_first=1, old_lock=1, new_lock=1,
               old_right=1, new_right=0, path="1")
    rows = [row, dict(row, path="2", new_first=0, new_right=1)]
    np.testing.assert_allclose(intervals(rows), [[50, 0, -50]] * 3)
    with pytest.raises(ValueError):
        intervals([row, row])
