"""Reconstruct equivalent launches from fitted trajectories, in a rim-centered frame."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swish import physics as ph


def targets(shot):
    last = shot["rows"][-1]
    x,y,h = shot["p_ref"]
    return [np.hypot(x,y),h,np.arctan2(y,x),last["angle"],last["along"],last["across"]]


def launch(a):
    """Batched equivalent of physics.aim for a common target height."""
    d,h,bearing,angle,long,side = a.T
    axis = np.stack([np.cos(bearing),np.sin(bearing)],1)
    start = np.column_stack([axis*d[:,None],h])
    delta = axis*(d+long)[:,None] + axis[:,::-1]*side[:,None]*[-1,1]
    span = np.linalg.norm(delta,axis=1)
    unit = -delta/span[:,None]
    slope = np.tan(np.radians(angle))
    r = span.copy()
    for _ in range(6):
        speed = r*np.sqrt(ph.G/(2*np.maximum(r*slope+h-ph.RIM_Z,.05)))
        v = np.column_stack([unit*speed[:,None],speed*slope])
        land = ph.crossing(start,v,np.full(len(a),ph.LIFT),h=1/60)
        r += span - np.linalg.norm(land-start[:,:2],axis=1)
    return start,v
