"""Runs the YOLO models straight on the GPU, without the library's slow
picture preparation on the CPU."""
import numpy as np
import torch

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:                                 # older ultralytics
    from ultralytics.utils.ops import non_max_suppression


class Net:
    """One detector. Call it with a batch from `load`."""

    def __init__(self, weights, device=0, conf=0.25, iou=0.5):
        from ultralytics import YOLO
        self.device = torch.device("cpu" if device == "cpu" else f"cuda:{device}")
        self.half = self.device.type == "cuda"
        m = YOLO(str(weights)).model.to(self.device).eval().fuse(verbose=False)
        self.m = m.half() if self.half else m.float()
        self.nc, self.conf, self.iou = len(m.names), conf, iou
        self.kpt = getattr(m, "kpt_shape", None)

    @torch.inference_mode()
    def __call__(self, x):
        """List of (N, 6 + joints) arrays: x1 y1 x2 y2 conf class, then x y conf each."""
        y = self.m(x.half() if self.half else x.float())
        y = y[0] if isinstance(y, (list, tuple)) else y
        return [r.float().cpu().numpy() for r in
                non_max_suppression(y.float(), self.conf, self.iou, nc=self.nc, max_det=100)]


@torch.inference_mode()
def prepare(imgs, device=0):
    """BGR pictures of one size (sides divisible by 32) -> RGB batch, 0 to 1."""
    dev = torch.device("cpu" if device == "cpu" else f"cuda:{device}")
    x = torch.from_numpy(np.ascontiguousarray(np.stack(imgs))).to(dev, non_blocking=True)
    x = x.flip(-1).permute(0, 3, 1, 2)
    return (x.half() if dev.type == "cuda" else x.float()) / 255


@torch.inference_mode()
def load(imgs, device=0):
    """1280x720 pictures padded to 736 high."""
    return torch.nn.functional.pad(prepare(imgs, device), (0, 0, 8, 8), value=114 / 255)


def unpad(r):
    """Undo the padding on one result of a Net."""
    r = r.copy()
    r[:, [1, 3]] -= 8
    r[:, 7::3] -= 8
    return r
