"""Clean the court keypoint labels and renumber them for our keypoint model.

A label is kept only if a flat court with real NBA dimensions explains it.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swish.court import IDS, LEFT, MIRROR, RIGHT, SLOT  # noqa: E402

SRC, OUT = ROOT / "data/kp", ROOT / "data/court"
W, H = 1280, 720
LOOSE = {8, 34, 11, 33}     # labelled off their real spot, see README


def clean(k):
    good = {}
    for pts in (LEFT, RIGHT):
        ids = [i for i in k if i in pts and i not in LOOSE]
        if len(ids) < 6:
            continue
        world = np.array([pts[i] for i in ids], np.float32)
        img = np.array([k[i] for i in ids], np.float32)
        if img.std() < 20:
            continue
        M, _ = cv2.findHomography(world, img, cv2.RANSAC, 6)
        if M is None:
            continue
        e = np.linalg.norm(cv2.perspectiveTransform(world[None], M)[0] - img, axis=1)
        if (e < 8).mean() < 0.8:
            continue
        good.update({i: k[i] for i, x in zip(ids, e) if x < 8})
    return good


if __name__ == "__main__":
    n = dict(train=0, val=0)
    for p in sorted(SRC.glob("*/labels/*.txt")):
        v = open(p).readline().split()[5:]
        k = {i // 3: (float(v[i]) * W, float(v[i + 1]) * H)
             for i in range(0, len(v), 3) if float(v[i + 2]) > 0}
        k = clean(k)
        if len(k) < 6:
            continue
        split = "train" if p.parent.parent.name != "test" else "val"
        img = cv2.imread(str(next((p.parent.parent / "images").glob(p.stem.replace("[", "?") + ".*"))))
        for d in ("images", "labels"):
            (OUT / split / d).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(OUT / split / "images" / f"{p.stem}.jpg"), cv2.resize(img, (W, H)))
        kp = " ".join(f"{k[i][0]/W:.5f} {k[i][1]/H:.5f} 2" if i in k else "0 0 0" for i in IDS)
        (OUT / split / "labels" / f"{p.stem}.txt").write_text(f"0 0.5 0.5 1 1 {kp}")
        n[split] += 1
    both = {**MIRROR, **{b: a for a, b in MIRROR.items()}}
    flip = [SLOT[both[i]] for i in IDS]
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: train/images\nval: val/images\n"
        f"kpt_shape: [{len(IDS)}, 3]\nflip_idx: {flip}\nnames: [court]\n")
    print(n)
