"""Compare 30 and 60 fps at identical endpoints on identical game folds."""
import numpy as np
from v2_data import rows, file
from v3_dense import evaluate


def dataset():
    rs = rows(bard=False)
    keep = [r for r in rs if file(r, "v3_native").exists()]
    x = np.empty((len(keep),17,160,160), np.uint8)
    for i,r in enumerate(keep):
        with np.load(file(r,"v3_native")) as z:
            assert z["t"].max() <= 1e-8
            x[i] = z["x"]
    print("included",len(keep),"of",len(rs),flush=True)
    return keep, x


if __name__ == "__main__":
    keep, x = dataset()
    for stride in (2,1):
        evaluate(keep,x[:,::stride],f"native{60//stride}")
