"""Transfer fitted landing offsets from disjoint BARD games using release views."""
import numpy as np
from threadpoolctl import threadpool_limits
from v2_data import rows,ROOT
from v4_inputs import aligned
from v4 import OUT,ridge,clean


def main():
    rs = rows(season=False)
    with np.load(OUT/"inputs.npz") as z:
        assert not set(z["game"]).intersection(r["game"] for r in rs)
        x = np.column_stack([z[k] for k in ("hands","body","wide")])
        paths = z["clip"]
    t = np.array([[r["shot"]["rows"][-1][k] for k in ("along","across","angle","dist","sim")] for r in rs])
    ok = (abs(t[:,:2])<1.5).all(1)
    train = np.column_stack([aligned(f"feats/mvit_{k}_release.npz","x",[r["path"] for r in rs])
                             for k in ("hands","body","wide")])
    m = ridge(train[ok],t[ok])
    p = m.predict(clean(x))
    np.savez(OUT/"physics.npz",clip=paths,x=np.column_stack([p,abs(p[:,:2])]))
    import pickle
    with open(OUT/"physical_head.pkl","wb") as f:
        pickle.dump(m,f)


if __name__=="__main__":
    with threadpool_limits(limits=3):
        main()
