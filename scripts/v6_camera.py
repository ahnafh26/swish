"""Carry a robust camera-position prior across earlier possessions, by game and side."""
from collections import defaultdict
import pickle
from pathlib import Path
import numpy as np
from v3_launch import ph
from v2_data import ROOT
from swish import camera as cam
from swish.engine import Engine


def prior(old,current):
    if len(old)<2:
        return current
    med = np.median(old[-8:],axis=0)
    if np.linalg.norm(med[:3]-current[:3])>6:
        return current
    return .5*current+.5*med


def error(obs,params,pose):
    X,U,D,w = obs
    C,roll = params[:3],params[3]
    p = cam.solve_pose(C,roll,X,U,D,w,pose)
    return np.median(abs(((cam.project(np.repeat(p[None],len(X),0),C,roll,X)-U)*D).sum(1)))


def main():
    with open(ROOT/"data/shots_season.pkl","rb") as f:
        shots = [r for r in pickle.load(f) if r.get("rows")]
    history = defaultdict(list)
    results = []
    for s in sorted(shots,key=lambda r:(r["game"],int(Path(r["path"]).stem))):
        side = s["side"]
        with open((ROOT/"data/cache"/s["path"]).with_suffix(".pkl"),"rb") as f:
            frames = pickle.load(f)
        obs = []
        for fr in frames:
            if fr.t>s["release"] or fr.lines is None or fr.lines[3]!=side:
                continue
            h = fr.of(1,.3)
            if not len(h):
                continue
            o = Engine._obs(None,{"f":fr,"hoop":h[h[:,4].argmax()]},side)
            if len(o[0])>=30:
                obs.append(o)
        if len(obs)<4:
            continue
        C,roll,poses,err = cam.solve_clip(obs[-10:-1],side)
        if not np.isfinite(err) or err>6:
            continue
        now = np.r_[C,roll]
        old = history[s["game"],side]
        adjusted = prior(old,now)
        if not np.array_equal(now,adjusted):
            results.append([error(obs[-1],q,poses[-1]) for q in (now,adjusted)])
        old.append(now)
    a = np.array(results)
    print("paired clips",len(a),"median and p90 line residuals",np.percentile(a,[50,90],axis=0))
    print("improved",sum(a[:,1]<a[:,0]))


if __name__=="__main__":
    main()
