"""Pre-cutoff visibility and viewing geometry on native 60 Hz windows."""
import cv2
import numpy as np
from v2_data import ROOT,file
from concurrent.futures import ThreadPoolExecutor

OUT = ROOT/"data/v5"


def geometry(z,patch):
    t = z["t"][z["ball_frame"]]-float(z["release"])
    boxes = z["ball"]
    def recent(kind):
        q = (t<=1e-8)&(t>=-.16)&(boxes[:,5]==kind)&(boxes[:,4]>.15)
        return boxes[q]
    b,h = recent(0),recent(1)
    if not len(b):
        raise ValueError("Missing ball anchor")
    width = np.median(b[:,2]-b[:,0])
    sharp = cv2.Laplacian(patch,cv2.CV_32F).var()
    contrast = patch.std()
    # Horizontal separation in ball diameters approximates transverse visibility.
    angle = -1.
    if len(h):
        angle = abs(np.median(h[:,0]+h[:,2])-b[-1,0]-b[-1,2])/(2*max(width,1))
    return [width,np.median(b[:,4]),min(len(b),5)/5,sharp,contrast,angle]


def one(path):
    r = {"path":str(path)}
    with np.load(file(r,"v3_native")) as v:
        if v["t"].max()>1e-8:
            raise ValueError("Future frame")
        x = v["x"][-5:,48:112,48:112].copy()
    with np.load(file(r,"track")) as z:
        q = geometry(z,x[-1,16:48,16:48])
    return x,q


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    with np.load(ROOT/"data/v4/inputs.npz") as z:
        paths = z["clip"]
    with ThreadPoolExecutor(3) as pool:
        patches,q = zip(*pool.map(one,paths))
    print(np.percentile(q,[10,33,50,67,90],axis=0))
    np.savez(OUT/"quality.npz",x=np.stack(patches),q=q,clip=paths)
