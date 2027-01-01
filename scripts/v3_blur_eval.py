"""Evaluate the release-frame blur estimates without player or body features."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from v2_data import ROOT,rows,folds
from v3_metrics import metrics


def main():
    with np.load(ROOT/"data/v3_blur.npz") as z:
        pred = dict(zip(z["clip"],z["pred"]))
    for player in (None,"Derrick White"):
        rs = [r for r in rows(bard=False) if r["path"] in pred and (player is None or r["player"]==player)]
        x = np.stack([pred[r["path"]] for r in rs])
        y = np.array([r["make"] for r in rs])
        f = folds([r["game"] for r in rs])
        p = np.zeros(len(rs))
        for k in range(5):
            m = HistGradientBoostingClassifier(max_leaf_nodes=4,max_iter=40,l2_regularization=10,
                                               early_stopping=False,random_state=1)
            p[f==k] = m.fit(x[f!=k],y[f!=k]).predict_proba(x[f==k])[:,1]
        print(player,metrics(y,p))
        for coverage in (.3,.5):
            q = np.argsort(-abs(p-.5))[:round(len(p)*coverage)]
            print(coverage, metrics(y[q],p[q]))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
