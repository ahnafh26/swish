"""Offline sensitivity only. Later fits must never be used for live predictions."""
import numpy as np
from v2_data import ROOT
from v3_physics import simulate
from v3_metrics import metrics


def main():
    with np.load(ROOT/"data/v3_physics.npz") as z:
        ok = z["valid"]
        t,p,y = (z[key][ok] for key in ("target","pred","y"))
    for name,cols in (("none",[]),("geometry",[0,1,2]),("angle",[3]),("long",[4]),
                      ("side",[5]),("both",[4,5]),("all",list(range(6)))):
        a = p.copy()
        a[:,cols] = t[:,cols]
        made = simulate(a,np.zeros((1,6)))
        m = metrics(y,made)
        print(name,m["in_calls"],round(m["accuracy"],4),round(m["balanced_accuracy"],4))


if __name__ == "__main__":
    main()
