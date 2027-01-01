"""Native 160px ball neighbourhood, 17 frames ending at estimated release."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from v2_data import rows, file
from v3_source import frames


def center(z):
    b = z["ball"]
    dt = float(z["release"]) - z["t"][z["ball_frame"]]
    ok = (b[:, 5] == 0) & (b[:, 4] >= .15) & (dt >= -1e-8) & (dt <= .068)
    if not ok.any():
        return None
    q = b[ok][np.argmax(b[ok, 4] - 40*dt[ok])]
    return (q[:2]+q[2:4])/2


def extract(r):
    out = file(r, "v3_native")
    if out.exists():
        return True
    with np.load(file(r, "track")) as z:
        xy = center(z)
    if xy is None:
        return False
    times, crops = [], []
    for t, img in frames(r):
        h, w = img.shape
        x, y = np.clip(np.rint(xy*[w/1280,h/720]).astype(int)-80, 0, [w-160,h-160])
        crops.append(img[y:y+160,x:x+160].copy())
        times.append(t)
    ts = np.array(times[-17:])
    if len(ts)!=17 or ts[-1]<-.018 or not np.allclose(np.diff(ts),1/60,atol=.002):
        return False
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, t=ts, x=np.stack(crops[-17:]), center=xy)
    tmp.replace(out)
    return True


if __name__ == "__main__":
    rs = rows(bard=False)
    good = 0
    with ThreadPoolExecutor(3) as pool:
        for i, ok in enumerate(pool.map(extract,rs),1):
            good += ok
            if i%250==0 or i==len(rs):
                print(i, good, flush=True)
