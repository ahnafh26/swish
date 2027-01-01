"""Train each cutoff from scratch using identical game splits and starting seeds."""
import numpy as np
import torch
from v2_data import file
from v3_windows import candidates, ENDS, window
from v3_dense import evaluate


def main():
    rs = [r for r in candidates() if file(r,"v3_windows").exists()]
    x = np.empty((len(rs),28,80,80),np.uint8)
    for i,r in enumerate(rs):
        with np.load(file(r,"v3_windows")) as z:
            x[i] = z["x"]
    print(len(rs),"shots",len(set(r["game"] for r in rs)),"games",flush=True)
    torch.backends.cudnn.deterministic = True
    for name in ENDS:
        print(name,flush=True)
        evaluate(rs,window(x,name),"timing_"+name)


if __name__ == "__main__":
    main()
