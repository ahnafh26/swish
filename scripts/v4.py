"""V4 game-separated stacking. Run after v4_inputs.py. Local research model."""
import pickle
import time
import numpy as np
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from v2_data import ROOT,folds
from v3_metrics import metrics

OUT = ROOT/"data/v4"
BLOCKS = ("hands","body","wide","motion","blur","form","physics")
NAMES = BLOCKS+("player","personal_form","vx","vy","vz","apex")


def clean(x):
    return np.nan_to_num(x.astype(float),nan=0.,posinf=0.,neginf=0.)


def ridge(x,y):
    return make_pipeline(StandardScaler(),Ridge(alpha=10*len(x))).fit(clean(x),y)


def fit_base(d,a):
    y = d["y"][a]
    models = {k:ridge(d[k][a],y) for k in BLOCKS}
    mean = y.mean()
    stats = {}
    residual = np.zeros_like(d["form"][a],dtype=float)
    for name in np.unique(d["player"][a]):
        mask = d["player"][a]==name
        form = clean(d["form"][a[mask]])
        stats[name] = ((y[mask].sum()+40*mean)/(mask.sum()+40),form.mean(0))
        residual[mask] = form-form.mean(0)
    models["personal"] = ridge(residual,y)
    q = a[np.isfinite(d["teacher"][a]).all(1)]
    x = np.column_stack([d[k][q] for k in BLOCKS[:4]])
    models["teacher"] = ridge(x,d["teacher"][q])
    return models,stats,mean


def base(model,d,b):
    models,stats,mean = model
    out = [models[k].predict(clean(d[k][b])) for k in BLOCKS]
    p,mu = zip(*(stats.get(name,(mean,np.zeros(d["form"].shape[1]))) for name in d["player"][b]))
    out.extend([p,models["personal"].predict(clean(d["form"][b])-mu)])
    x = np.column_stack([d[k][b] for k in BLOCKS[:4]])
    return np.column_stack([*out,models["teacher"].predict(clean(x))])


def stack(d,a,details=False):
    g = d["game"][a]
    inner = folds(g,4,seed=77)
    z = np.empty((len(a),len(NAMES)))
    for j in range(4):
        tr = a[inner!=j]
        te = a[inner==j]
        assert not set(d["game"][tr]).intersection(d["game"][te])
        z[inner==j] = base(fit_base(d,tr),d,te)
    meta = make_pipeline(StandardScaler(),LogisticRegression(C=.005))
    meta.fit(z,d["y"][a])
    result = fit_base(d,a),meta
    return (result,z) if details else result


def predict(model,d,b):
    m,meta = model
    return meta.predict_proba(base(m,d,b))[:,1]


def main():
    with np.load(OUT/"inputs.npz") as z:
        d = dict(z)
    with np.load(OUT/"physics.npz") as z:
        assert np.array_equal(z["clip"],d["clip"])
        d["physics"] = z["x"]
    y = d["y"]
    f = folds(d["game"])
    p = np.zeros(len(y))
    threshold = np.zeros(len(y))
    timing = []
    variants = {name:np.zeros(len(y)) for name in NAMES}
    for k in range(5):
        a,b = np.flatnonzero(f!=k),np.flatnonzero(f==k)
        assert not set(d["game"][a]).intersection(d["game"][b])
        model,z = stack(d,a,details=True)
        test = base(model[0],d,b)
        from sklearn.base import clone
        for j,name in enumerate(NAMES):
            keep = np.arange(len(NAMES))!=j
            reduced = clone(model[1]).fit(z[:,keep],y[a])
            variants[name][b] = reduced.predict_proba(test[:,keep])[:,1]
        p[b] = predict(model,d,b)
        threshold[b] = y[a].mean()
        for i in b[:30]:
            start = time.perf_counter()
            predict(model,d,[i])
            timing.append(1000*(time.perf_counter()-start))
        print(k,len(b),flush=True)
    print("cached ms",np.percentile(timing,[50,95]))
    for name,cut in (("standard",.5),("balanced",threshold)):
        call = p>=cut
        print(name,"correct",sum(call==y),"IN",call.sum(),"hits",y[call].sum())
    print(metrics(y,p))
    for name,q in variants.items():
        print("without",name,int(((q>=.5)==y).sum()),round(metrics(y,q)["auc"],4))
    np.savez(OUT/"oof.npz",clip=d["clip"],game=d["game"],y=y,p=p,cut=threshold,fold=f)
    with open(OUT/"model.pkl","wb") as stream:
        pickle.dump(stack(d,np.arange(len(y))),stream)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()


