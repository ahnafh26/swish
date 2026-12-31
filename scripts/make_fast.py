"""Compile the detectors for this graphics card with TensorRT. Same boxes, about
twice as fast. Optional, needs:  pip install tensorrt-cu12 onnx

    python scripts/make_fast.py              # a few minutes, once -> models/*.engine
"""
import sys
from pathlib import Path

import tensorrt as trt
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
SIZES = dict(ball=(736, 1280), court=(544, 960), pose=(736, 1280))


def build(name):
    m = YOLO(str(ROOT / f"models/{name}.pt")).model.eval().fuse(verbose=False).half().cuda()
    m.model[-1].export, m.model[-1].format = True, "onnx"
    onnx = ROOT / f"models/{name}.onnx"
    torch.onnx.export(m, (torch.zeros(1, 3, *SIZES[name]).half().cuda(),), str(onnx), opset_version=17,
                      input_names=["x"], output_names=["y"], dynamo=False)
    del m
    torch.cuda.empty_cache()
    b = trt.Builder(trt.Logger(trt.Logger.ERROR))
    net = b.create_network(0)
    if not trt.OnnxParser(net, trt.Logger(trt.Logger.ERROR)).parse(onnx.read_bytes()):
        raise SystemExit(f"could not read {onnx}")
    onnx.with_suffix(".engine").write_bytes(b.build_serialized_network(net, b.create_builder_config()))
    onnx.unlink()
    print(name, "done", flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:] or SIZES:
        build(n)
