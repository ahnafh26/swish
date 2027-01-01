"""Check detected ball rise using only observations through the crop endpoint."""
import numpy as np
from v2_data import ROOT
from v3_metrics import metrics
import csv



def displacement(z):
    b = z["ball"]
    dt = float(z["release"]) - z["t"][z["ball_frame"]]
    pts = []
    for t in (0,2/30):
        sel = (dt>=-1e-8)&(abs(dt-t)<.005)&(b[:,5]==0)&(b[:,4]>=.15)
        if not sel.any():
            return np.nan
        q = b[sel][b[sel,4].argmax()]
        pts.append((q[:2]+q[2:4])/2)
    dx,dy = pts[1]-pts[0]
    return dy if abs(dx)<80 else np.nan


if __name__ == "__main__":
    with open(ROOT/"docs/contact_audit.csv") as f:
        labels = {r["clip"]:r["first_clear_gap_or_status"] for r in csv.DictReader(f)}
    with np.load(ROOT/"data/v3_native60.npz") as z:
        paths,y,logits = z["clip"],z["made"],z["balanced_logits"]
    rise = []
    for p in paths:
        with np.load((ROOT/"data/track"/p).with_suffix(".npz")) as z:
            rise.append(displacement(z))
    good = (np.array(rise)>=12)&(np.array(rise)<=85)
    for label in ("gap","off","held","unclear"):
        mask = np.array([("gap" if labels.get(p,"").isdigit() else labels.get(p))==label for p in paths])
        print(label,good[mask].sum(),mask.sum())
    print(metrics(y[good],1/(1+np.exp(-logits[good]))))

