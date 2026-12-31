"""Runs the YOLO models straight on the GPU, without the library's slow
picture preparation on the CPU."""
import os
from pathlib import Path

import numpy as np
import torch

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:                                 # older ultralytics
    from ultralytics.utils.ops import non_max_suppression


class Fast:
    """A detector compiled by scripts/make_fast.py. One picture at a time inside."""

    def __init__(self, path):
        import tensorrt as trt
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(path).read_bytes())
        self.run = self.engine.create_execution_context()
        self.shape = tuple(self.engine.get_tensor_shape("y"))

    def __call__(self, x):
        out = torch.empty((len(x), *self.shape[1:]), dtype=torch.half, device=x.device)
        stream = torch.cuda.current_stream().cuda_stream
        for a, y in zip(x.contiguous(), out):
            self.run.set_tensor_address("x", a.data_ptr())
            self.run.set_tensor_address("y", y.data_ptr())
            self.run.execute_async_v3(stream)
        return out


class Net:
    """One detector. Call it with a batch from `load`."""

    def __init__(self, weights, device=0, conf=0.25, iou=0.5):
        from ultralytics import YOLO
        self.device = torch.device("cpu" if device == "cpu" else f"cuda:{device}")
        self.half = self.device.type == "cuda"
        m = YOLO(str(weights)).model.to(self.device).eval().fuse(verbose=False)
        self.m = m.half() if self.half else m.float()
        self.nc, self.conf, self.iou = len(m.names), conf, iou
        fast = Path(weights).with_suffix(".engine")
        if self.half and fast.exists() and not os.environ.get("SWISH_PLAIN"):
            try:
                self.m = Fast(fast)
            except Exception as e:                  # built for another card or driver
                print(f"not using {fast.name}: {e}")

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
