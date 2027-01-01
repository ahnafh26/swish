"""V6 candidate. Compare paired V5 and V6 calls without overwriting production."""
import pickle
import numpy as np
from threadpoolctl import threadpool_limits
from v5 import OUT,load,fit,predict,folds,metrics

DEST = OUT.parent/"v6"


def inputs():
    d = load()
    with np.load(OUT.parent/"v6_inverse.npz") as z:
        if not np.array_equal(d["clip"],z["clip"]):
            raise ValueError("Clip mismatch")
        d["recover"] = np.column_stack([d["recover"],z["x"],z["x"][:,:5]-d["recover"][:,:5]])
    return d


def main():
    DEST.mkdir(exist_ok=True)
    d = inputs()
    f = folds(d["game"])
    y = d["y"]
    p = np.zeros(len(y))
    for k in range(5):
        a,b = np.flatnonzero(f!=k),np.flatnonzero(f==k)
        assert not set(d["game"][a]).intersection(d["game"][b])
        p[b] = predict(fit(d,a),d,b)
    with np.load(OUT/"oof.npz") as old:
        assert np.array_equal(old["clip"],d["clip"]) and np.array_equal(old["fold"],f)
        correct = (old["p"]>=.5)==y
    now = (p>=.5)==y
    print(metrics(y,p),"gained",sum(now&~correct),"lost",sum(correct&~now))
    np.savez(DEST/"oof.npz",clip=d["clip"],y=y,p=p,fold=f)
    with open(DEST/"model.pkl","wb") as stream:
        pickle.dump(fit(d,np.arange(len(y))),stream)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
