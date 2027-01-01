"""Test history vs one snapshot with strict elapsed-time cutoffs and game splits."""
import sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v2_data import ROOT,rows,folds
from v3_metrics import metrics
sys.path.insert(0,str(ROOT))
from swish.model import features


def prefix(shot,cut):
    return [r for r in shot["rows"] if r["flown"]<=cut+1e-8]


def summarize(x):
    last = x[-1]
    recent = x[-5:]
    return np.r_[last,recent.mean(0),recent.std(0),last-recent[0]]


def score(X,y,f,held=range(5)):
    p = np.full((len(y),2),np.nan)
    for k in held:
        tr,te = f!=k,f==k
        models = [make_pipeline(StandardScaler(),LogisticRegression(C=.01,max_iter=500)),
                  HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,l2_regularization=8,
                                                 early_stopping=False,random_state=11)]
        for i,m in enumerate(models):
            p[te,i] = m.fit(X[tr],y[tr]).predict_proba(X[te])[:,1]
    return p.mean(1)


def main():
    rs = rows(season=False)
    y = np.array([r["make"] for r in rs])
    game = np.array([r["game"] for r in rs])
    f = folds(game)
    saved = {}
    for cut in (.1,.2,.4,.6,.8,1.):
        histories = [prefix(r["shot"],cut) for r in rs]
        ok = np.array([bool(h) for h in histories])
        X = np.stack([summarize(np.stack([features(r) for r in h[-5:]])) for h in histories if h])
        print(cut,ok.sum(),flush=True)
        saved[str(cut)+"_available"] = ok
        for label,data in (("last",X[:,:X.shape[1]//4]),("history",X)):
            p = score(data,y[ok],f[ok])
            print(label,metrics(y[ok],p),flush=True)
            saved[str(cut)+label] = p
    np.savez(ROOT/"data/v3_history.npz",**saved,y=y,game=game,fold=f)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

