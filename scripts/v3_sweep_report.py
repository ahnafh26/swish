"""Compare paired accuracy by resampling games, preserving all shots within each."""
import numpy as np
from v3_windows import ENDS, candidates
from v3_metrics import metrics
from v2_data import ROOT


def interval(delta, games):
    _, group = np.unique(games,return_inverse=True)
    sums = np.bincount(group,weights=delta)
    counts = np.bincount(group)
    ids = np.random.default_rng(42).integers(len(sums),size=(5000,len(sums)))
    return np.percentile(sums[ids].sum(1)/counts[ids].sum(1),[2.5,97.5])


def main():
    lookup = {r["path"]:r["game"] for r in candidates()}
    for name in ENDS:
        with np.load(ROOT/f"data/v3_timing_{name}.npz") as z:
            if name=="original":
                paths, y, folds = z["clip"],z["made"],z["fold"]
                games = np.array([lookup[p] for p in paths])
                print(len(paths),len(set(games)),1-y.mean())
            assert all(np.array_equal(z[k],a) for k,a in zip(("clip","made","fold"),(paths,y,folds)))
            for key in ("balanced_logits","adjusted_logits"):
                p = 1/(1+np.exp(-z[key]))
                correct = ((p>=.5)==y).astype(float)
                print(name,key,metrics(y,p),interval(correct-(y==0),games))


if __name__ == "__main__":
    main()
