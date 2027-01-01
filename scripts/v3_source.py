"""Measure source cadence near estimated release using consecutive luma differences."""
import av
import numpy as np
from v2_data import ROOT, file, rows


def frames(r, span=.3):
    with np.load(file(r, "track")) as z:
        end = float(z["release"])
    with av.open(str(ROOT / "clips/bard" / r["path"])) as c:
        v = c.streams.video[0]
        zero = (v.start_time or 0) * v.time_base
        c.seek(max(0, int((float(zero)+end-span)/v.time_base)), stream=v)
        for f in c.decode(v):
            t = f.time - float(zero) - end
            if t > 1e-8:
                break
            if t >= -span-1e-8:
                yield t, f.to_ndarray(format="gray")


def audit(r):
    seq = list(frames(r))
    if len(seq) < 5:
        return None
    t, images = zip(*seq)
    d = np.abs(np.diff(np.stack(images)[:, ::4, ::4].astype(np.int16), axis=0)).mean((1, 2))
    a, b = np.median(d[::2]), np.median(d[1::2])
    return 1/np.median(np.diff(t)), min(a,b), max(a,b), min(a,b)/max(a,b,1e-8)


if __name__ == "__main__":
    sample = np.random.default_rng(42).permutation(rows(bard=False))[:60]
    data = np.array([q for r in sample if (q := audit(r)) is not None])
    print(len(data), "clips, fps, lower and higher alternating frame differences, ratio")
    print(np.percentile(data, [10, 50, 90], axis=0))
    print("strong alternating pattern", sum(data[:, 3] < .25))
