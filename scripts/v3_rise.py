"""Estimate local rising motion at the crop center with backward optical flow."""
import csv
import cv2
import numpy as np
from v2_data import ROOT
from v3_metrics import metrics


def rise(x):
    y, w = np.mgrid[-6:7:3,-6:7:3]
    p = np.stack([w.ravel(),y.ravel()],1).astype(np.float32)+80
    q, status, err = cv2.calcOpticalFlowPyrLK(x[-1],x[-4],p,None,winSize=(15,15),maxLevel=2)
    ok = (status.ravel()==1)&(err.ravel()<30)
    if ok.sum()<10:
        return np.nan
    return float(np.median((q-p)[ok,1]))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with open(ROOT/"docs/contact_audit.csv") as f:
        labels = {r["clip"]:r["first_clear_gap_or_status"] for r in csv.DictReader(f)}
    with np.load(ROOT/"data/v3_native60.npz") as z:
        paths,y,logits = z["clip"],z["made"],z["balanced_logits"]
    speeds = []
    for path in paths:
        with np.load((ROOT/"data/v3_native"/path).with_suffix(".npz")) as z:
            speeds.append(rise(z["x"]))
    good = (np.array(speeds)>=9)&(np.array(speeds)<=65)
    for label in ("gap","off","held","unclear"):
        mask = np.array([("gap" if labels.get(p,"").isdigit() else labels.get(p))==label for p in paths])
        print(label,good[mask].sum(),mask.sum())
    for mask in (good,~good):
        print(metrics(y[mask],1/(1+np.exp(-logits[mask]))))
    np.savez(ROOT/"data/v3_rise.npz",clip=paths,rise=speeds,good=good)
