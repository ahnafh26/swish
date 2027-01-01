"""Cross-fitted flight teacher and release-only kernel student."""
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from v2_data import ROOT, folds, rows
from v3_metrics import metrics


def flight(s):
    keys = ("sim","along","across","sd_along","sd_across","angle","rms","hit")
    return [
        min(s["rows"],key=lambda q:abs(q["left"]-t))[k]
        for t in (.8,.6,.4,.2,0) for k in keys]


def kernel(rs):
    K = 0
    for view in ("hands","body","wide"):
        with np.load(ROOT/f"data/feats/mvit_{view}_release.npz") as z:
            idx = {p:i for i,p in enumerate(z["path"])}
            x = z["x"][[idx[r["path"]] for r in rs]].astype(float)
        x /= np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)
        K += x@x.T/3
    return K


def teach(x,y,games,a,b):
    assert not set(games[a]).intersection(games[b])
    m = HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=9,l2_regularization=5,
                                       early_stopping=False,random_state=42)
    return m.fit(x[a],y[a]).predict_proba(x[b])[:,1]


def main():
    rs = [r for r in rows(season=False) if r["shot"]["rows"]]
    g = np.array([r["game"] for r in rs])
    y = np.array([r["make"] for r in rs],float)
    x = np.array([flight(r["shot"]) for r in rs])
    K = kernel(rs)
    f = folds(g)
    p = np.zeros((len(rs),4))
    for k in range(5):
        a,b = np.flatnonzero(f!=k),np.flatnonzero(f==k)
        p[b,0] = teach(x,y,g,a,b)
        inner = folds(g[a],4,seed=42)
        soft = np.zeros(len(a))
        for j in range(4):
            soft[inner==j] = teach(x,y,g,a[inner!=j],a[inner==j])
        targets = np.column_stack((y[a],(y[a]+soft)/2,soft))
        mean = targets.mean(0)
        coef = np.linalg.solve(K[np.ix_(a,a)]+3*np.eye(len(a)),targets-mean)
        p[b,1:] = np.clip(mean+K[np.ix_(b,a)]@coef,0,1)
    for label,q in zip(("flight teacher","hard labels","mixed","teacher only"),p.T):
        print(label,json.dumps(metrics(y,q)))
    np.savez(ROOT/"data/v3_distill.npz",p=p,y=y,fold=f,clip=[r["path"] for r in rs])


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()
