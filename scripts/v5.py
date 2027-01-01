"""V5 offline release ensemble. Each held-out game is excluded from both stages."""
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v4 import fit_base,base,clean,ridge,folds,ROOT
from v5_quality import OUT
from v3_metrics import metrics


def load():
    with np.load(ROOT/"data/v4/inputs.npz") as z:
        d = dict(z)
    for key,path,col in [("physics",ROOT/"data/v4/physics.npz","x"),
                         ("quality",OUT/"quality.npz","q"),("recover",OUT/"recovered.npz","x")]:
        with np.load(path) as z:
            if not np.array_equal(z["clip"],d["clip"]):
                raise ValueError("Clip order mismatch")
            d[key] = z[col]
    return d


def visibility(q):
    width,confidence,count,sharp,contrast,_ = q.T
    return (np.clip(width/32,0,1)+confidence+count+np.clip(sharp/1200,0,1)+np.clip(contrast/42,0,1))/5


def group(q):
    return np.digitize(q[:,5],[0,12,20])


def train(d,a):
    g = group(d["quality"])
    specialists = {}
    for k in np.unique(g[a]):
        ids = a[g[a]==k]
        if len(ids)>=50:
            specialists[k] = ridge(inputs(d,ids),d["y"][ids])
    return (fit_base(d,a),ridge(d["recover"][a],d["y"][a]),
            ridge(inputs(d,a),d["y"][a]),specialists)


def inputs(d,b):
    return clean(np.column_stack([d[k][b] for k in ("recover","motion","quality","form","blur","physics")]))


def experts(m,d,b):
    old,ball,global_model,specialists = m
    q = d["quality"][b]
    x = inputs(d,b)
    global_p = global_model.predict(x)
    local_p = global_p.copy()
    for key,model in specialists.items():
        ok = group(q)==key
        if ok.any():
            local_p[ok] = model.predict(x[ok])
    return np.column_stack([base(old,d,b),ball.predict(d["recover"][b]),global_p,local_p,
                            visibility(q),q,visibility(q)*(local_p-global_p)])


def fit(d,a):
    f = folds(d["game"][a],4,seed=77)
    z = None
    for k in range(4):
        tr,te = a[f!=k],a[f==k]
        assert not set(d["game"][tr]).intersection(d["game"][te])
        h = experts(train(d,tr),d,te)
        if z is None:
            z = np.empty((len(a),h.shape[1]))
        z[f==k] = h
    head = make_pipeline(StandardScaler(),LogisticRegression(C=.005)).fit(z,d["y"][a])
    return train(d,a),head


def predict(m,d,b):
    return m[1].predict_proba(experts(m[0],d,b))[:,1]


def main():
    d = load()
    y = d["y"]
    f = folds(d["game"])
    p = np.zeros(len(y))
    for k in range(5):
        a,b = np.flatnonzero(f!=k),np.flatnonzero(f==k)
        assert not set(d["game"][a]).intersection(d["game"][b])
        p[b] = predict(fit(d,a),d,b)
        print(k,len(b),flush=True)
    print("all",metrics(y,p))
    quality = visibility(d["quality"])
    for label,rank in (("visibility",quality),("confidence",abs(p-.5)),
                       ("both",abs(p-.5)*quality)):
        for frac in (.3,.5):
            ids = np.argsort(-rank)[:round(len(y)*frac)]
            print(label,frac,metrics(y[ids],p[ids]))
    np.savez(OUT/"oof.npz",clip=d["clip"],game=d["game"],fold=f,p=p,y=y,quality=quality)
    with open(OUT/"model.pkl","wb") as stream:
        pickle.dump(fit(d,np.arange(len(y))),stream)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
