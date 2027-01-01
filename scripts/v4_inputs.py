"""V4 development inputs. No shot result or post-cutoff ball samples in features."""
import numpy as np
from v2_data import ROOT, rows, file


def motion(z):
    t = z["t"][z["ball_frame"]]-float(z["release"])
    b = z["ball"]
    centers = []
    for i in range(-5,1):
        q = b[(t<=1e-8)&(abs(t-i/30)<.005)&(b[:,5]==0)&(b[:,4]>.15)]
        centers.append(q[q[:,4].argmax(),:4] if len(q) else np.full(4,np.nan))
    boxes = np.array(centers)
    xy = (boxes[:,:2]+boxes[:,2:])/2
    delta = np.diff(xy,axis=0)
    return np.r_[xy[-1],delta.ravel(),np.diff(delta,axis=0).ravel(),
                 (boxes[:,2:]-boxes[:,:2]).ravel()]


def aligned(name,key,paths,field="path"):
    with np.load(ROOT/"data"/name) as z:
        values = z[key]
        lookup = dict(zip(z[field],values))
        return np.stack([lookup.get(p,np.full(values.shape[1],np.nan)) for p in paths])


def main():
    rs = [r for r in rows(bard=False) if file(r,"v3_native").exists()]
    paths = [r["path"] for r in rs]
    moves,release = [],[]
    for r in rs:
        with np.load(file(r,"track")) as z:
            moves.append(motion(z))
            release.append(float(z["release"]))
    data = {}
    for view in ("hands","body","wide"):
        data[view] = aligned(f"feats/mvit_{view}_release.npz","x",paths)
    data["blur"] = aligned("v3_blur.npz","pred",paths,"clip")
    data["form"] = aligned("feats/form.npz","x",paths)
    data["teacher"] = aligned("tracked/matched.npz","targets",paths,"clip")[:,2:]
    out = ROOT/"data/v4"
    out.mkdir(exist_ok=True)
    np.savez(out/"inputs.npz",**data,clip=paths,motion=moves,release=release,
             game=[r["game"] for r in rs],player=[r["player"] for r in rs],
             y=[r["make"] for r in rs])
    print(len(rs),np.isfinite(data["teacher"][:,0]).sum())


if __name__=="__main__":
    main()
