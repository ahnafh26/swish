"""NBA court points in the rim frame (see physics.py), feet converted to metres.

Point numbers follow the court keypoint dataset. Names are for a hoop on the left
of the picture, where +y is the far sideline. For a hoop on the right the frame
turns with the hoop, so +y is the near sideline.
"""
import numpy as np

FT = 0.3048
BASE = -5.25 * FT       # baseline, 5'3" behind the rim centre
SIDE = 25 * FT
CORNER = 22 * FT        # three point line in the corners
ARC = 23.75 * FT
BREAK = float(np.sqrt(ARC**2 - CORNER**2))
LANE = 8 * FT
FOUL = 19 * FT + BASE
HASH = 28 * FT + BASE
HALF = 47 * FT + BASE

LEFT = {
    0: (BASE, SIDE), 1: (BASE, CORNER), 3: (BASE, LANE), 4: (BASE, -LANE),
    6: (BASE, -CORNER), 7: (BASE, -SIDE), 8: (0, 0), 9: (BREAK, CORNER),
    11: (BREAK, -CORNER), 12: (FOUL, LANE), 13: (FOUL, 0), 14: (FOUL, -LANE),
    16: (HASH, SIDE), 17: (ARC, 0), 18: (HASH, -SIDE),
    20: (HALF, SIDE), 22: (HALF, 0), 24: (HALF, -SIDE),
}
# same spot at the other end, by point number
MIRROR = {0: 35, 1: 36, 3: 38, 4: 39, 6: 41, 7: 42, 8: 34, 9: 32, 11: 33, 12: 29,
          13: 30, 14: 31, 16: 26, 17: 27, 18: 28, 20: 20, 22: 22, 24: 24}
RIGHT = {MIRROR[k]: (x, -y) for k, (x, y) in LEFT.items()}

# compact ids used by our own keypoint model
IDS = sorted(set(LEFT) | set(RIGHT))
SLOT = {k: i for i, k in enumerate(IDS)}


def side_points(side):
    """{model slot: (x, y, 0)} for a hoop on the 'left' or 'right'."""
    pts = LEFT if side == "left" else RIGHT
    return {SLOT[k]: (x, y, 0.0) for k, (x, y) in pts.items()}
