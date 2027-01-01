"""Offline wrist separation proxy. Compare to fitted flight, never to outcome."""
import pickle
import numpy as np
from v2_data import ROOT, file


def crossing(t, gap, threshold=.16):
    # Interpolate first separation following two nearby wrist observations.
    for i in range(2,len(t)):
        if (t[i]-t[i-2] <= .101 and max(gap[i-2:i]) <= threshold < gap[i]
                and gap[i]-gap[i-1] >= .025):
            return t[i-1]+(t[i]-t[i-1])*(threshold-gap[i-1])/(gap[i]-gap[i-1])
    return None


def estimate(z):
    ts, b, kp, box = (z[k] for k in ("t","ball","kp","box"))
    bf, pf = z["ball_frame"], z["frame"]
    old = float(z["release"])
    times, gaps = [], []
    for i in np.flatnonzero(abs(ts-old)<=.167):
        q = b[(bf==i)&(b[:,5]==0)&(b[:,4]>=.15)]
        if not len(q):
            continue
        a = q[q[:,4].argmax()]
        xy = (a[:2]+a[2:4])/2
        p = (pf==i)&(box[:,3]-box[:,1]>60)
        wrists = kp[p,9:11]
        valid = (wrists[:,:,2]>.35)&(wrists[:,:,1]<box[p,1,None]+.3*(box[p,3]-box[p,1])[:,None])
        if valid.any():
            d = np.linalg.norm(wrists[:,:,:2]-xy,axis=2)/(box[p,3]-box[p,1])[:,None]
            times.append(ts[i])
            gaps.append(d[valid].min())
    return crossing(times,gaps)


if __name__ == "__main__":
    errors = []
    with open(ROOT/"data/shots_season.pkl","rb") as f:
        for r in pickle.load(f):
            if r.get("release") is None or not file(r,"track").exists():
                continue
            with np.load(file(r,"track")) as z:
                old, new = float(z["release"]), estimate(z)
            errors.append([old-r["release"], (old if new is None else new)-r["release"],new is not None])
    e = np.array(errors)
    print("pairs, crossings",len(e),e[:,2].sum())
    for d in e[:,:2].T:
        print("median abs ms, within 33.4ms, within 100ms",np.median(abs(d))*1000,
              np.mean(abs(d)<=.0334),np.mean(abs(d)<=.1001))
