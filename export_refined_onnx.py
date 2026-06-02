"""Export the composed baseline-plus-refiner Generator to submission ONNX."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from export_onnx import export_to_onnx
from src.refiner import count_parameters, load_refined_generator


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--refiner-ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("submission_refined.onnx"))
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    generator = load_refined_generator(
        args.base_ckpt,
        args.refiner_ckpt,
        device="cpu",
        use_ema=not args.no_ema,
    )
    params = count_parameters(generator)
    print(f"Composed G: {params / 1e6:.3f}M params")
    if params >= 40_000_000:
        raise ValueError("Composed Generator must remain under 40M parameters")
    export_to_onnx(generator, args.out, opset=args.opset)


if __name__ == "__main__":
    main()
