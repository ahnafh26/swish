"""V5 confidence gate and motion transfer check. No ranking across incoming shots."""
import numpy as np
from v5 import load,OUT,visibility


def decision(p,quality,min_confidence=.8,min_quality=.7):
    if not (0<=p<=1 and 0<=quality<=1):
        raise ValueError("Invalid make estimate or quality")
    if quality<min_quality or max(p,1-p)<min_confidence:
        return "PASS"
    return "IN" if p>=.5 else "OUT"


if __name__=="__main__":
    d = load()
    with np.load(OUT/"oof.npz") as z:
        assert np.array_equal(d["clip"],z["clip"])
        p,y,q = z["p"],z["y"],z["quality"]
    # 30 Hz detector displacement vs predicted pixels per 60 Hz frame.
    delta = d["motion"][:,10:12]/2
    good = np.isfinite(delta).all(1)&(np.linalg.norm(delta,axis=1)<35)
    print("pairs",good.sum(),"correlations",
          [np.corrcoef(delta[good,i],d["recover"][good,i])[0,1] for i in range(2)])
    for bar in (.65,.7,.75,.8):
        calls = np.array([decision(a,b,bar) for a,b in zip(p,q)])
        keep = calls!="PASS"
        print(bar,keep.sum(),sum(calls=="IN"),sum((calls[keep]=="IN")==y[keep]),sum(y[keep]==0))
