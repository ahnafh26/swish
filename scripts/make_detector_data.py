"""Cut 640 px native-resolution crops from the E-BARD frames for the detector.

Frames from the held-out test games never go in the training set.
"""
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from get_clips import ROOT, TEST

SRC = ROOT / "data/ebard/yolo"
OUT = ROOT / "data/det"
S = 640


def crops(img, boxes, rng, n):
    h, w = img.shape[:2]
    balls = boxes[boxes[:, 0] == 0]
    hoops = boxes[boxes[:, 0] == 1]
    for k in range(n):
        focus = balls if k < 2 else hoops
        if len(focus):
            c = focus[rng.randrange(len(focus)), 1:3]
            x = int(c[0] - rng.uniform(0.1, 0.9) * S)
            y = int(c[1] - rng.uniform(0.1, 0.9) * S)
        else:
            x, y = rng.randint(0, w - S), rng.randint(0, h - S)
        x, y = min(max(x, 0), w - S), min(max(y, 0), h - S)
        lines = []
        for c, cx, cy, bw, bh in boxes:
            x1, x2 = np.clip([cx - bw / 2 - x, cx + bw / 2 - x], 0, S)
            y1, y2 = np.clip([cy - bh / 2 - y, cy + bh / 2 - y], 0, S)
            if (x2 - x1) * (y2 - y1) < 0.4 * bw * bh:
                continue
            lines.append(f"{int(c)} {(x1+x2)/2/S:.5f} {(y1+y2)/2/S:.5f} {(x2-x1)/S:.5f} {(y2-y1)/S:.5f}")
        yield img[y:y + S, x:x + S], lines


def one(p):
    held = any(p.name.startswith(g) for g in TEST)
    split = "val" if held else "train"
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    txt = p.parent.parent / "labels" / (p.stem + ".txt")
    b = np.array([l.split() for l in open(txt)], float).reshape(-1, 5)
    b[:, 1:] *= [w, h, w, h]
    if w != 1280:
        img = cv2.resize(img, (1280, 720))
        b[:, 1:] *= [1280 / w, 720 / h, 1280 / w, 720 / h]
    for i, (c, lines) in enumerate(crops(img, b, random.Random(p.name), 1 if held else 3)):
        name = f"{p.stem}_{i}"
        cv2.imwrite(str(OUT / split / "images" / f"{name}.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (OUT / split / "labels" / f"{name}.txt").write_text("\n".join(lines))
    return split


if __name__ == "__main__":
    for s in ("train", "val"):
        for d in ("images", "labels"):
            (OUT / s / d).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, sorted(SRC.glob("*/images/*.jpg"))))
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: train/images\nval: val/images\n"
        "names: [ball, hoop, player, referee]\n")
    print({s: got.count(s) for s in set(got)}, "frames")
