"""Linearized speed recovery assuming all other camera and launch parameters known."""
import numpy as np
from v6_precision import shots,perturb,ph
from swish import camera


def main():
    p,v = shots(5000)
    y = ph.simulate(p,v)["made"]
    t = np.arange(13)/60
    C = np.array([12.,30.,10.])
    d = p-C
    pose = np.column_stack([np.arctan2(d[:,0],d[:,1]),np.arctan2(-d[:,2],np.linalg.norm(d[:,:2],axis=1)),np.full(len(p),np.log(3400))])
    def project(e):
        return camera.project(pose,C,0,ph.flight(p,perturb(v,"speed",e),t))
    jac = (project(.001)-project(-.001))/.002
    noise = np.random.default_rng(63).normal(size=jac.shape)
    for n in (2,4,7,13):
        j = jac[:,:n]
        error = (noise[:,:n]*j).sum((1,2))/(j*j).sum((1,2))
        for sd in (.1,.25,.5,1.):
            est = perturb(v,"speed",error*sd)
            print(round(t[n-1]*1000),sd,round(np.median(abs(error*sd)),4),
                  round((ph.simulate(p,est)["made"]==y).mean(),4))


if __name__=="__main__":
    main()
