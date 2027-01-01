"""Predict Game Pulse targets from broadcast release embeddings only."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from v3_pulse import BASE,rows
from v3_distill import kernel,folds,metrics


def main():
    bypath = {r["path"]:r for r in rows(bard=False)}
    with np.load(BASE/"matched.npz") as z:
        rs = [bypath[p] for p in z["clip"]]
        t = z["targets"][:,2:]
    y = np.array([r["make"] for r in rs])
    g = np.array([r["game"] for r in rs])
    K = kernel(rs)
    f = folds(g)
    pred = np.zeros_like(t)
    scores = np.zeros((len(y),3))

    def fit(a,b):
        mean = t[a].mean(0)
        return mean+K[np.ix_(b,a)]@np.linalg.solve(K[np.ix_(a,a)]+np.eye(len(a))*.5,t[a]-mean)

    for k in range(5):
        a,b = np.flatnonzero(f!=k),np.flatnonzero(f==k)
        pred[b] = fit(a,b)
        inner = folds(g[a],4,seed=42)
        cross = np.zeros_like(t[a])
        for j in range(4):
            cross[inner==j] = fit(a[inner!=j],a[inner==j])
        for i,(train,test) in enumerate(((cross,pred[b]),(t[a],t[b]))):
            m = HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=4,l2_regularization=10,
                                               early_stopping=False,random_state=1)
            scores[b,i] = m.fit(train,y[a]).predict_proba(test)[:,1]
        scores[b,2] = y[a].mean()+K[np.ix_(b,a)]@np.linalg.solve(K[np.ix_(a,a)]+3*np.eye(len(a)),y[a]-y[a].mean())
    print("correlations", [np.corrcoef(q,r)[0,1] for q,r in zip(t.T,pred.T)])
    for name,p in zip(("paired student","tracking diagnostic","direct video"),scores.T):
        print(name,metrics(y,p.clip(0,1)))
    np.savez(BASE/"paired_predictions.npz",scores=scores,y=y,game=g,pred=pred,truth=t)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
