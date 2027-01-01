"""Paired game bootstrap of median depth-error changes in centimetres."""
import numpy as np
from v2_data import ROOT

for cut in (.1,.2,.4):
    with np.load(ROOT/f"data/depth_{cut}.npz") as z:
        ok = z["ok"]
        err = 100*abs(z["a"][ok,:,0]-z["ref"][ok,None])
        games = z["game"][ok]
        print(cut,len(set(games)),1-z["y"].mean())
    groups = [np.flatnonzero(games==g) for g in np.unique(games)]
    rng = np.random.default_rng(42)
    m = np.array([np.median(err[np.concatenate([groups[i] for i in draw])],axis=0)
                  for draw in rng.integers(len(groups),size=(2000,len(groups)))])
    print(np.percentile(m[:,1:]-m[:,:1],[2.5,97.5],axis=0))
