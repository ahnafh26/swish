"""Synthetic sensitivity. Change one quantity at a time with all others known."""
import numpy as np
from v3_launch import launch,ph


def shots(n,seed=61):
    r = np.random.default_rng(seed)
    return launch(np.column_stack([r.uniform(6.6,9,n),r.normal(2.65,.12,n),
        r.uniform(-1.5,1.5,n),r.normal(49,3,n),r.normal(0,.19,n),r.normal(0,.095,n)]))


def perturb(v,key,error):
    h = np.linalg.norm(v[:,:2],axis=1)
    az = np.arctan2(v[:,1],v[:,0])
    el = np.arctan2(v[:,2],h)
    speed = np.linalg.norm(v,axis=1)
    if key=="speed":
        speed += error
    elif key=="azimuth":
        az += np.radians(error)
    elif key=="elevation":
        el += np.radians(error)
    else:
        raise ValueError(key)
    return speed[:,None]*np.column_stack([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])


if __name__=="__main__":
    p,v = shots(10000)
    y = ph.simulate(p,v)["made"]
    print("baseline",1-y.mean())
    e = np.random.default_rng(62).normal(size=len(p))
    for key,levels in dict(speed=[.01,.025,.05,.075,.1,.2,.3],
                           elevation=[.1,.25,.5,1,2,3],azimuth=[.1,.25,.5,1,2],
                           lift=[.001,.002,.003,.005]).items():
        for sd in levels:
            pred = ph.simulate(p,v,lift=ph.LIFT+sd*e) if key=="lift" else ph.simulate(p,perturb(v,key,sd*e))
            print(key,sd,round(np.mean(pred["made"]==y),4),flush=True)
