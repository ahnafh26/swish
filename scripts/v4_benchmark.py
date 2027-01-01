"""Recompute release video embeddings on cached views; excludes detection and tracking."""
import pickle
import time
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from v2_features import net,prepare
from v2_data import file,clip
from v4 import OUT,predict,clean


def main():
    with np.load(OUT/"inputs.npz") as z:
        d = dict(z)
    with open(OUT/"model.pkl","rb") as f:
        model = pickle.load(f)
    with open(OUT/"physical_head.pkl","rb") as f:
        head = pickle.load(f)
    m,size = net("mvit")
    m = m.cuda().half().eval()
    times = []
    with torch.inference_mode():
        for i in np.random.default_rng(17).choice(len(d["clip"]),35,replace=False):
            with np.load(file({"path":d["clip"][i]})) as z:
                x = [clip(z,k,.001) for k in ("hands","body","wide")]
            single = {k:d[k][[i]] for k in ("player","motion","blur","form")}
            torch.cuda.synchronize()
            t = time.perf_counter()
            h = m(torch.cat([prepare(torch.from_numpy(v[None]).cuda(),size) for v in x]).half()).float().cpu().numpy()
            for k,v in zip(("hands","body","wide"),h):
                single[k] = v[None]
            p = head.predict(clean(h.reshape(1,-1)))
            single["physics"] = np.column_stack([p,abs(p[:,:2])])
            predict(model,single,[0])
            times.append((time.perf_counter()-t)*1000)
    print("3 views plus fusion ms, median and p95",np.percentile(times[5:],[50,95]))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()

