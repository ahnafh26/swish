"""Shadow-score the five-frame model at fixed times and existing lock decisions."""
import pickle
import numpy as np
from v3_history import ROOT, rows, prefix, features, summarize, score, threadpool_limits
from swish.model import Model
from swish.engine import LAST


def locked(s,m):
    lo,hi = m.bars["80"]
    for i,r in enumerate(s["rows"]):
        p = m(r)
        if p<=lo or p>=hi or r["left"]<=LAST:
            return s["rows"][:i+1]
    return s["rows"]


def main():
    m = Model.load()
    train = [r["shot"] for r in rows(season=False)]
    with open(ROOT/"data/shots_season.pkl","rb") as f:
        test = [s for s in pickle.load(f) if s.get("rows")]
    assert not {s["game"] for s in train}.intersection(s["game"] for s in test)
    for cut in (.6,.8,"lock"):
        data = []
        for group,shots in enumerate((train,test)):
            for s in shots:
                h = locked(s,m) if cut=="lock" else prefix(s,cut)
                if h:
                    data.append((group,s["make"],m(h[-1]),summarize(np.stack([features(q) for q in h[-5:]]))))
        split,y,live,x = map(np.array,zip(*data))
        te = split==1
        pred = score(x,y,split,held=(1,))[te]
        print(cut,te.sum(),flush=True)
        for name,p in (("existing",live[te]),("history",pred),("average",(live[te]+pred)/2)):
            print(name,int(((p>=.5)==y[te]).sum()),int((p>=.5).sum()),np.mean((p-y[te])**2))


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
