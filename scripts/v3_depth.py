"""Paired early-flight fits. Later landing estimates are scoring references only."""
import numpy as np
from v2_data import ROOT, rows
from v3_launch import ph
from swish import camera
from swish.predict import ShotFit
from v3_metrics import metrics


class RadiusFit(ShotFit):
    radii = None

    def _res(self,x,ts,poses,uv,sd):
        residual = super()._res(x,ts,poses,uv,sd)
        if self.radii is None:
            return residual
        good = np.isfinite(self.radii)
        if good.sum()<2:
            return residual
        pos = ph.flight(x[:,:3],x[:,3:6],ts,lift=x[:,6])
        rot = camera.rot(poses[:,0],poses[:,1],self.roll)
        depth = np.einsum("ti,kti->kt",rot[:,2],pos-self.C)
        apparent = ph.BALL_R*np.exp(poses[:,2])/np.maximum(depth,1)
        diff = apparent[:,good]-self.radii[good]
        # Remove constant edge bias so only change in apparent radius matters.
        return np.hstack((residual,(diff-diff.mean(1,keepdims=True))/1.2))


def compare(s,z,cut):
    t,poses,uv,_ = s["track"]
    n = int((t<=cut+1e-8).sum())
    out = []
    for center,radius in ((False,False),(True,False),(False,True),(True,True)):
        fit = RadiusFit(*s["C"],s["p_ref"])
        if radius:
            fit.radii = z[:n,2]
        xy = uv[:n]+(np.nan_to_num(z[:n,:2]) if center else 0)
        fit.update(t[:n],poses[:n],xy)
        out.append([fit.landing()[0][0],fit.probability(256)[0]])
    return out


def main():
    rs = np.random.default_rng(314).choice(rows(season=False),600,replace=False)
    zs = [np.load((ROOT/"data/v3_edges"/r["path"]).with_suffix(".npy")) for r in rs]
    print("usable",np.isfinite(np.concatenate(zs)[:,2]).mean())
    y = np.array([r["make"] for r in rs])
    ref = np.array([r["shot"]["rows"][-1]["along"] for r in rs])
    for cut in (.1,.2,.4):
        a = np.array([compare(r["shot"],z,cut) for r,z in zip(rs,zs)])
        ok = (abs(ref)<1.5)&np.array([r["shot"]["rows"][-1]["flown"]>cut for r in rs])
        print(cut,ok.sum(),flush=True)
        for name,(land,p) in zip(("base","center","radius","both"),a.transpose(1,2,0)):
            m = metrics(y,p)
            print(name,"median abs cm",np.median(abs(land[ok]-ref[ok]))*100,
                  "auc",m["auc"],"acc",m["accuracy"],"brier",m["brier"],flush=True)
        np.savez(ROOT/f"data/depth_{cut}.npz",a=a,ref=ref,ok=ok,y=y,
                 game=[r["game"] for r in rs],clip=[r["path"] for r in rs])


if __name__=="__main__":
    main()
