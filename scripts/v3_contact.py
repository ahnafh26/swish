"""Outcome-blind contact sheets. Positive offsets for offline annotation only."""
import av
import cv2
import numpy as np
from v2_data import ROOT, rows, file

OUT = ROOT/"data/contact"
OFFSETS = range(-5, 6)


def sample():
    pool = sorted((r for r in rows(bard=False) if file(r,"v3_native").exists()),
                  key=lambda r:r["path"])
    return np.random.default_rng(773).choice(pool,24,replace=False)


def strip(r):
    with np.load(file(r,"track")) as z:
        end = float(z["release"])
    with np.load(file(r,"v3_native")) as z:
        center = z["center"]
        end += float(z["t"][-1])
    images = {}
    with av.open(str(ROOT/"clips/bard"/r["path"])) as c:
        v = c.streams.video[0]
        zero = (v.start_time or 0)*v.time_base
        c.seek(max(0,int((end+float(zero)-.12)/v.time_base)),stream=v)
        for f in c.decode(v):
            delta = (f.time-float(zero)-end)*60
            if delta>5.5:
                break
            i = round(delta)
            if i in OFFSETS and abs(delta-i)<.1:
                img = f.to_ndarray(format="bgr24")
                h,w = img.shape[:2]
                x,y = np.clip(np.rint(center*[w/1280,h/720]).astype(int)-56,0,[w-112,h-112])
                images[i] = img[y:y+112,x:x+112].copy()
    return np.stack([images[i] for i in OFFSETS])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    batch = sample()
    for start in range(0,len(batch),6):
        lines = []
        for j in range(start,start+6):
            tiles = strip(batch[j])
            np.save(OUT/f"{j}.npy",tiles)
            line = np.hstack(tiles)
            for i,t in enumerate(OFFSETS):
                cv2.putText(line,f"{j}/{t:+}",(112*i+1,109),0,.38,(0,255,255),1)
            lines.append(line)
        cv2.imwrite(str(OUT/f"{start}.png"),np.vstack(lines))


