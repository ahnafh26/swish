"""Offline replay correspondence pilot. Approximate visual anchors, no outcome input."""
import cv2
import numpy as np
from v2_data import ROOT


def align(anchors,steps=5):
    a = np.array(anchors)
    if a.ndim!=2 or a.shape[1]!=2 or np.any(a[:,1]<=a[:,0]):
        raise ValueError("Expected release and later rim frames per camera")
    return np.rint(np.linspace(a[:,0],a[:,1],steps)).astype(int)


if __name__=="__main__":
    ids = align([(1116,1164),(2008,2049)])
    video = cv2.VideoCapture(str(ROOT/"clips/famous/kawhi_2019_all_angles.mp4"))
    strips = []
    for view in ids.T:
        frames = []
        for i in view:
            video.set(cv2.CAP_PROP_POS_FRAMES,int(i))
            ok,img = video.read()
            if not ok:
                raise ValueError(i)
            frames.append(cv2.resize(img,(320,180)))
        strips.append(np.hstack(frames))
    video.release()
    out = ROOT/"out/v6_replay.jpg"
    out.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(out),np.vstack(strips)):
        raise IOError(out)
