"""Game-held-out prediction from raw 25 Hz arc prefixes. Time zero is first sample."""
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from v2_data import ROOT, folds
from v3_metrics import metrics


def features(p):
    # Rotate to the initial shooter-to-rim axis using only the first observation.
    start = p[:,0,:2]
    d = np.linalg.norm(start,axis=1)
    u = start/d[:,None]
    radial = np.einsum("nti,ni->nt",p[:,:,:2],u)
    side = np.einsum("nti,ni->nt",p[:,:,:2],u[:,::-1]*[-1,1])
    local = np.stack((radial,side,p[:,:,2]),axis=2)
    x = [start,d,local.reshape(len(p),-1)]
    if p.shape[1]>=3:
        t = np.arange(p.shape[1])*.04
        design = np.column_stack([np.ones_like(t),t])
        linear = local.copy()
        linear[:,:,2] += 4.905*t**2
        fit = np.einsum("it,ntj->nij",np.linalg.pinv(design),linear)
        v = fit[:,1]
        fall = (v[:,2]+np.sqrt(np.maximum(0,v[:,2]**2+19.62*(fit[:,0,2]-3.048))))/9.81
        land = fit[:,0,:2]+fall[:,None]*v[:,:2]
        x.extend([v,fall,land,abs(land),np.linalg.norm(land,axis=1)])
    return np.column_stack(x)


def main():
    with open(ROOT/"data/tracked/arcs.pkl","rb") as f:
        arcs = pickle.load(f)
    shots = [s for s in arcs if len(s["p"])>=21]
    p = np.stack([s["p"][:21] for s in shots])
    g = np.array([s["game"] for s in shots])
    y = np.array([s["make"] for s in shots])
    f = folds(g)
    out = {}
    for n in (1,3,6,11,16,21):
        x = features(p[:,:n])
        pred = np.zeros(len(y))
        for k in range(5):
            a,b = f!=k,f==k
            assert not set(g[a]).intersection(g[b])
            model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,
                l2_regularization=8,early_stopping=False,random_state=42)
            pred[b] = model.fit(x[a],y[a]).predict_proba(x[b])[:,1]
        print((n-1)*40,metrics(y,pred),flush=True)
        out[str((n-1)*40)] = pred
    np.savez(ROOT/"data/tracked/prefix.npz",y=y,game=g,fold=f,**out)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
