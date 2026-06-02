"""Generate a sample grid from the frozen baseline and a trained SR refiner."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torchvision.utils as vutils

from src.refiner import count_parameters, load_refined_generator


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--refiner-ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("refined_grid.png"))
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--nrow", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    generator = load_refined_generator(
        args.base_ckpt,
        args.refiner_ckpt,
        device=device,
        use_ema=not args.no_ema,
    )
    print(f"Composed G: {count_parameters(generator) / 1e6:.3f}M params")

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    latents = torch.randn(args.n, 512, generator=rng)
    images = []
    for z in latents.split(1):
        images.append(generator(z.to(device)).cpu())
    grid = vutils.make_grid(torch.cat(images), nrow=args.nrow, padding=2, normalize=True, value_range=(-1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vutils.save_image(grid, args.out)
    print(f"Saved {args.n} samples -> {args.out}")


if __name__ == "__main__":
    main()
