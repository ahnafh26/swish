"""Train the ball/hoop/player detector and the court keypoint model.

    python scripts/train_models.py ball
    python scripts/train_models.py court
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO, settings

ROOT = Path(__file__).resolve().parent.parent
RUNS = {
    "ball": dict(base="yolo11s.pt", data="det", imgsz=640, batch=8, epochs=14,
                 mosaic=0.5, close_mosaic=4, scale=0.4, hsv_h=0.01),
    "court": dict(base="yolo11n-pose.pt", data="court", imgsz=960, batch=6, epochs=50,
                  mosaic=0.0, scale=0.25, translate=0.1, degrees=2, pose=20.0),
}

if __name__ == "__main__":
    settings.update({"sync": False})
    name = sys.argv[1]
    cfg = dict(RUNS[name])
    if len(sys.argv) > 2:
        cfg["epochs"] = int(sys.argv[2])
    model = YOLO(cfg.pop("base"))
    data = ROOT / "data" / cfg.pop("data") / "data.yaml"
    model.train(data=str(data), project=str(ROOT / "runs"), name=name, exist_ok=True,
                workers=3, amp=True, plots=False, seed=0, **cfg)
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(ROOT / "runs" / name / "weights/best.pt", ROOT / "models" / f"{name}.pt")
