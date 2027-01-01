"""What a network that learned from 240,000 human action videos sees in each view.

    python scripts/v2_features.py hands body wide --cut release    -> data/feats/<net>_<view>_<cut>.npz
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torchvision.models.video as tv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v2_data import CUTS, ROOT, clip, file, rows  # noqa: E402

NETS = {"mvit": (tv.mvit_v2_s, tv.MViT_V2_S_Weights.KINETICS400_V1, 224),
        "r2p1": (tv.r2plus1d_18, tv.R2Plus1D_18_Weights.KINETICS400_V1, 112)}


def net(name):
    make, weights, size = NETS[name]
    m = make(weights=weights)
    if name == "mvit":
        m.head = torch.nn.Identity()
    else:
        m.fc = torch.nn.Identity()
    return m, size


def prepare(x, size):
    """(batch, time, h, w, 3) uint8 on the card -> what the networks want."""
    b, t, h, w, _ = x.shape
    x = x.permute(0, 1, 4, 2, 3).flatten(0, 1).float() / 255
    x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", antialias=h > size)
    return ((x - 0.45) / 0.225).unflatten(0, (b, t)).transpose(1, 2)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("views", nargs="+")
    a.add_argument("--net", default="mvit")
    a.add_argument("--cut", default="release", choices=CUTS)
    a = a.parse_args()
    m, size = net(a.net)
    m = m.cuda().eval().half()
    todo = rows()
    for view in a.views:
        out = ROOT / f"data/feats/{a.net}_{view}_{a.cut}.npz"
        out.parent.mkdir(exist_ok=True)
        old = dict(zip(*(np.load(out)[k] for k in ("path", "x")))) if out.exists() else {}
        new, t0 = [r for r in todo if r["path"] not in old], time.time()
        get = lambda r: clip(np.load(file(r)), view, CUTS[a.cut])
        with ThreadPoolExecutor(4) as ex, torch.inference_mode():
            for i in range(0, len(new), 64):
                part = new[i:i + 64]
                x = np.stack(list(ex.map(get, part)))
                for j in range(0, len(part), 8):
                    f = m(prepare(torch.from_numpy(x[j:j + 8]).cuda(), size).half()).float().cpu().numpy()
                    old.update(zip([r["path"] for r in part[j:j + 8]], f))
        np.savez(out, path=np.array(list(old)), x=np.stack(list(old.values())))
        print(a.net, view, a.cut, len(old), "clips,", len(new), "new,", round(time.time() - t0), "s", flush=True)
