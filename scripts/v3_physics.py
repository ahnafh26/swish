"""Learn shot parameters from release views and simulate uncertain trajectories."""
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.linear_model import LogisticRegression
from v2_data import ROOT, rows, folds
from v3_distill import kernel
from v3_launch import targets, launch, ph
from v3_metrics import metrics


def fit(K,t,a,b):
    mean = t[a].mean(0)
    coef = np.linalg.solve(K[np.ix_(a,a)]+3*np.eye(len(a)),t[a]-mean)
    return mean + K[np.ix_(b,a)]@coef


def simulate(pred,noise):
    # Common random draws avoid differences from independent simulation noise.
    x = (pred[:,None,:]+noise[None,:,:]).reshape(-1,6)
    x[:,0] = x[:,0].clip(5,13)
    x[:,3] = x[:,3].clip(25,65)
    x[:,4:] = x[:,4:].clip(-1.5,1.5)
    start,v = launch(x)
    made = ph.simulate(start,v)["made"]
    return made.reshape(len(pred),len(noise)).mean(1)


def main():
    rs = rows(season=False)
    t = np.array([targets(r["shot"]) for r in rs])
    valid = (np.abs(t[:,4:])<=1.5).all(1)&(t[:,3]>=25)&(t[:,3]<=65)
    g = np.array([r["game"] for r in rs])
    y = np.array([r["make"] for r in rs])
    print(len(rs),len(set(g)),valid.sum(),flush=True)
    K = kernel(rs)
    f = folds(g)
    pred = np.zeros_like(t)
    raw = np.zeros(len(rs))
    prob = np.zeros(len(rs))
    for k in range(5):
        a,b = np.flatnonzero((f!=k)&valid),np.flatnonzero(f==k)
        assert not set(g[a]).intersection(g[b])
        pred[b] = fit(K,t,a,b)
        inner = folds(g[a],4,seed=13)
        oof = np.zeros_like(t[a])
        for j in range(4):
            oof[inner==j] = fit(K,t,a[inner!=j],a[inner==j])
        residual = t[a]-oof
        noise = np.random.default_rng(77+k).choice(residual,96,replace=False)
        score = simulate(oof,noise)
        raw[b] = simulate(pred[b],noise)
        model = LogisticRegression().fit(score[:,None],y[a])
        prob[b] = model.predict_proba(raw[b,None])[:,1]
        print(k,raw[b].mean(),flush=True)
    print("raw",metrics(y,raw),"calibrated",metrics(y,prob))
    def physical(z):
        _,v = launch(z)
        return np.column_stack([z[:,[0,3,4,5]],np.linalg.norm(v,axis=1),v[:,2]])
    actual, measures = physical(t[valid]), physical(pred[valid])
    print("distance angle long side speed vertical")
    print("correlation",[round(float(np.corrcoef(u,v)[0,1]),3) for u,v in zip(actual.T,measures.T)])
    print("MAE",np.abs(actual-measures).mean(0))
    print("late fit control",metrics(y[valid],simulate(t[valid],np.zeros((1,6)))))
    np.savez(ROOT/"data/v3_physics.npz",clip=[r["path"] for r in rs],pred=pred,
             target=t,valid=valid,raw=raw,p=prob,y=y,fold=f)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()

