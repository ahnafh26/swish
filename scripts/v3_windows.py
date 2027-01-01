"""Matched source windows for the release timing sensitivity experiment."""
from concurrent.futures import ThreadPoolExecutor
import av
import cv2
import numpy as np
from v2_data import ROOT, file, rows
from v3_displacement import displacement

ENDS = {"original":0, "shift0":2, "shift50":5, "shift100":8, "shift150":11}


def window(x, name):
    start = ENDS[name]
    if x.shape[1] != 28:
        raise ValueError("Expected offsets -16 through +11")
    return x[:,start:start+17]


def extract(r):
    out = file(r,"v3_windows")
    if out.exists():
        return True
    with np.load(file(r,"track")) as z:
        if not 12 <= displacement(z) <= 85:
            return False
        end = float(z["release"])
    with np.load(file(r,"v3_native")) as z:
        end += float(z["t"][-1])
        center = z["center"]
    images = {}
    with av.open(str(ROOT/"clips/bard"/r["path"])) as c:
        v = c.streams.video[0]
        v.codec_context.thread_count = 2
        zero = float((v.start_time or 0)*v.time_base)
        c.seek(max(0,int((end+zero-.3)/v.time_base)),stream=v)
        for f in c.decode(v):
            delta = (f.time-zero-end)*60
            if delta > 11.1:
                break
            i = round(delta)
            if -16 <= i <= 11 and abs(delta-i)<.01:
                img = f.to_ndarray(format="gray")
                h,w = img.shape
                x,y = np.clip(np.rint(center*[w/1280,h/720]).astype(int)-160,0,[w-320,h-320])
                images[i] = cv2.resize(img[y:y+320,x:x+320],(80,80),interpolation=cv2.INTER_AREA)
    if len(images)!=28:
        return False
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp,x=np.stack([images[i] for i in range(-16,12)]),end=end)
    tmp.replace(out)
    return True


def candidates():
    return [r for r in rows(bard=False) if file(r,"v3_native").exists()]


if __name__ == "__main__":
    cv2.setNumThreads(1)
    rs = candidates()
    good = 0
    with ThreadPoolExecutor(3) as pool:
        for i,ok in enumerate(pool.map(extract,rs),1):
            good += ok
            if i%300==0 or i==len(rs):
                print(i,good,flush=True)
