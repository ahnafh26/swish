"""Estimate subpixel center corrections and apparent radii on radial color edges."""
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from v2_data import ROOT, rows

theta = np.arange(40)*np.pi/20
rays = np.column_stack((np.cos(theta),np.sin(theta)))
design = np.column_stack((rays,np.ones(len(rays))))


def edge(img, xy, radius):
    r = np.arange(-5,5.1,.25)+radius
    grid = xy+rays[:,None,:]*r[None,:,None]
    pixels = cv2.remap(img,grid.astype("f"),None,cv2.INTER_LINEAR).astype(float)
    strength = np.linalg.norm(pixels[:,6:]-pixels[:,:-6],axis=2)
    rr = r[3:-3]
    score = strength*np.exp(-.5*((rr-radius)/3)**2)
    i = score.argmax(1)
    weight = np.clip(score.max(1)/60,0,1)
    if (weight>.4).sum()<18:
        return np.full(3,np.nan)
    for _ in range(3):
        w = np.sqrt(weight[:,None])
        fit = np.linalg.lstsq(w*design,w[:,0]*rr[i],rcond=None)[0]
        weight = weight/np.maximum(1,abs(design@fit-rr[i])/1.5)
    return fit if np.linalg.norm(fit[:2])<3 else np.full(3,np.nan)


def extract(r):
    s = r["shot"]
    t,pose,uv,_ = s["track"]
    n = int((t<=.40001).sum())
    result = np.full((n,3),np.nan)
    v = cv2.VideoCapture(str(ROOT/"clips/bard"/r["path"]))
    try:
        fps = v.get(cv2.CAP_PROP_FPS)
        if not v.isOpened() or not fps or not n:
            return result
        ids = np.rint((s["release"]+t[:n])*fps).astype(int)
        v.set(cv2.CAP_PROP_POS_FRAMES,int(ids[0]))
        j = 0
        for k in range(ids[0],ids[-1]+1):
            ok,img = v.read()
            if not ok:
                break
            if k==ids[j]:
                if img.shape[:2]!=(720,1280):
                    img = cv2.resize(img,(1280,720))
                radius = .1195*np.exp(pose[j,2])/np.linalg.norm(s["C"][0]-s["p_ref"])
                result[j] = edge(img,uv[j],radius)
                j += 1
                if j==n:
                    break
    finally:
        v.release()
    return result


if __name__=="__main__":
    cv2.setNumThreads(1)
    rs = np.random.default_rng(314).choice(rows(season=False),600,replace=False)
    with ThreadPoolExecutor(2) as pool:
        for i,z in enumerate(pool.map(extract,rs)):
            out = (ROOT/"data/v3_edges"/rs[i]["path"]).with_suffix(".npy")
            out.parent.mkdir(exist_ok=True,parents=True)
            np.save(out,z)
            if (i+1)%100==0:
                print(i+1,flush=True)
