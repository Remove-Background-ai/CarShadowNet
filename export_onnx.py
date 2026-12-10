"""Export a ShadowNet checkpoint to ONNX for Triton (onnxruntime backend).

    python export_onnx.py pretrained/v2/<run>/best.pt shadownet.onnx

Input  "matte":  float32 [B, 1, 512, 512], car matte in 0..1
Output "shadow": float32 [B, 1, 512, 512], shadow opacity in 0..1 (sigmoid already applied)
"""
import argparse
from pathlib import Path

import onnx
import torch

from model import ShadowUNet, count_parameters


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("out")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()

    model = ShadowUNet.from_checkpoint(args.checkpoint).float().eval()
    print(f"params {count_parameters(model):,}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    x = torch.rand(1, 1, 512, 512)
    torch.onnx.export(
        model, (x,), str(out), dynamo=False, opset_version=args.opset,
        input_names=["matte"], output_names=["shadow"],
        dynamic_axes={"matte": {0: "batch"}, "shadow": {0: "batch"}},
    )
    onnx.checker.check_model(onnx.load(str(out)))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
