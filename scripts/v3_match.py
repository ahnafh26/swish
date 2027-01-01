"""Candidate pairs by game, period, clock and shot location. No outcome matching."""
import json
import numpy as np
from v3_pulse import BASE, rows


def match(a,period,clock,x,y):
    ids = np.flatnonzero((a[:,0]==period)&(abs(a[:,1]-clock)<2)&(a[:,5]>=9))
    hits = []
    for i in ids:
        if i<1 or a[i-1,5]>=9 or i+5>len(a):
            continue
        q = a[i-1:i+5]
        if not np.allclose(np.diff(q[:,2]),.2,atol=.03):
            continue
        pos = q[:,3:].copy()
        pos[:,:2] *= np.sign(pos[1,0])
        pos[:,0] = 41.75-pos[:,0]
        start = pos[0]+(pos[1]-pos[0])*(9-pos[0,2])/(pos[1,2]-pos[0,2])
        gap = np.hypot(start[0]-y,start[1]+x)
        if gap>5 or pos[1:,2].max()<12:
            continue
        t = q[1:,2]-q[1,2]
        c = np.polyfit(t,pos[1:],2)
        v = c[1]
        if np.dot(v[:2],start[:2])>=0:
            continue
        hits.append([q[1,2],gap,*v,pos[1:,2].max()])
    return hits[0] if len(hits)==1 else None


def pairs():
    clocks = json.loads((BASE/"clocks.json").read_text())
    cache = {}
    for r in rows(bard=False):
        g = r["game"].split("-")[-1]
        path = BASE/f"pulse_{g.zfill(10)}.npy"
        if not path.exists():
            continue
        if g not in cache:
            cache[g] = np.load(path)
        e = r["path"].split("/")[-1][:-4]
        p,m,s = map(int,clocks[f"{g}_{e}"])
        yield r,match(cache[g],p,60*m+s,r["x"]/10,r["y"]/10)


if __name__=="__main__":
    data = list(pairs())
    keep = [(r,q) for r,q in data if q is not None]
    z = np.array([q for _,q in keep])
    print(len(data),len(keep),len(set(r["game"] for r,q in keep)),np.median(z,0))
    np.savez(BASE/"matched.npz",clip=[r["path"] for r,q in keep],targets=z)

