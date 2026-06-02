"""Lightweight 256 -> 1024 super-resolution refiner.

The provided 256 GAN remains frozen. This module learns a conservative RGB
residual at 512 and 1024 so the initial composed model is exactly the bilinear
upsampled baseline instead of a randomly initialized high-resolution GAN.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from src.model import Generator, build_baseline_256_generator


@dataclass
class RefinerConfig:
    channels_256: int = 64
    channels_512: int = 48
    channels_1024: int = 32
    blocks_256: int = 8
    blocks_512: int = 3
    blocks_1024: int = 2
    expansion: int = 2
    residual_scale: float = 0.1

    def __post_init__(self) -> None:
        for name in ("channels_256", "channels_512", "channels_1024", "expansion"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("blocks_256", "blocks_512", "blocks_1024"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.residual_scale <= 0:
            raise ValueError("residual_scale must be positive")

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "RefinerConfig":
        return cls(**values)


class ResidualBlock(nn.Module):
    """Regular residual block used while features are still 256-scale."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * self.conv2(F.leaky_relu(self.conv1(x), 0.2))


class DepthwiseResidualBlock(nn.Module):
    """Compute-conscious residual block for 512 and 1024 feature maps."""

    def __init__(self, channels: int, expansion: int):
        super().__init__()
        hidden = channels * expansion
        self.expand = nn.Conv2d(channels, hidden, kernel_size=1)
        self.depthwise = nn.Conv2d(
            hidden, hidden, kernel_size=3, padding=1, groups=hidden
        )
        self.project = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.expand(x), 0.2)
        h = F.leaky_relu(self.depthwise(h), 0.2)
        return x + 0.1 * self.project(h)


class SuperResolutionRefiner(nn.Module):
    """Refine a 256 image into a restrained 1024 image."""

    def __init__(self, cfg: RefinerConfig):
        super().__init__()
        self.cfg = cfg
        self.stem = nn.Conv2d(3, cfg.channels_256, kernel_size=3, padding=1)
        self.body_256 = nn.Sequential(
            *[ResidualBlock(cfg.channels_256) for _ in range(cfg.blocks_256)]
        )
        self.up_512 = nn.Sequential(
            nn.Conv2d(
                cfg.channels_256, cfg.channels_512 * 4, kernel_size=3, padding=1
            ),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.body_512 = nn.Sequential(
            *[
                DepthwiseResidualBlock(cfg.channels_512, cfg.expansion)
                for _ in range(cfg.blocks_512)
            ]
        )
        self.to_rgb_512 = nn.Conv2d(cfg.channels_512, 3, kernel_size=3, padding=1)
        self.up_1024 = nn.Sequential(
            nn.Conv2d(
                cfg.channels_512, cfg.channels_1024 * 4, kernel_size=3, padding=1
            ),
            nn.PixelShuffle(2),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.body_1024 = nn.Sequential(
            *[
                DepthwiseResidualBlock(cfg.channels_1024, cfg.expansion)
                for _ in range(cfg.blocks_1024)
            ]
        )
        self.to_rgb_1024 = nn.Conv2d(cfg.channels_1024, 3, kernel_size=3, padding=1)

        # Start from an exact bilinear-upsampled baseline image.
        nn.init.zeros_(self.to_rgb_512.weight)
        nn.init.zeros_(self.to_rgb_512.bias)
        nn.init.zeros_(self.to_rgb_1024.weight)
        nn.init.zeros_(self.to_rgb_1024.bias)

    def forward_with_aux(
        self, image_256: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if image_256.ndim != 4 or image_256.size(1) != 3:
            raise ValueError("image_256 must have shape (B, 3, H, W)")

        h = self.body_256(F.leaky_relu(self.stem(image_256), 0.2))
        h = self.body_512(self.up_512(h))
        residual_512 = self.to_rgb_512(h)
        image_512 = F.interpolate(
            image_256, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        image_512 = image_512 + self.cfg.residual_scale * residual_512

        h = self.body_1024(self.up_1024(h))
        residual_1024 = self.to_rgb_1024(h)
        image_1024 = F.interpolate(
            image_512, scale_factor=2.0, mode="bilinear", align_corners=False
        )
        image_1024 = image_1024 + self.cfg.residual_scale * residual_1024
        image_1024 = image_1024.clamp(-1.0, 1.0)

        return image_1024, {
            "image_512": image_512.clamp(-1.0, 1.0),
            "residual_rms_512": residual_512.square().mean().sqrt(),
            "residual_rms_1024": residual_1024.square().mean().sqrt(),
        }

    def forward(self, image_256: torch.Tensor) -> torch.Tensor:
        image_1024, _ = self.forward_with_aux(image_256)
        return image_1024


class RefinedGenerator(nn.Module):
    """Submission generator: z -> frozen baseline G -> SR refiner -> 1024 RGB."""

    def __init__(self, baseline: Generator, refiner: SuperResolutionRefiner):
        super().__init__()
        self.baseline = baseline.eval()
        self.refiner = refiner
        self.z_dim = baseline.z_dim
        for parameter in self.baseline.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "RefinedGenerator":
        super().train(mode)
        self.baseline.eval()
        return self

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            image_256 = self.baseline(z)
        return self.refiner(image_256)


class PatchDiscriminator(nn.Module):
    """Small local discriminator for optional texture refinement."""

    def __init__(self, base_channels: int = 48, max_channels: int = 256):
        super().__init__()
        channels = [
            base_channels,
            min(base_channels * 2, max_channels),
            min(base_channels * 4, max_channels),
            max_channels,
        ]
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            layers.extend(
                [
                    spectral_norm(
                        nn.Conv2d(
                            in_channels, out_channels, kernel_size=4, stride=2, padding=1
                        )
                    ),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            in_channels = out_channels
        layers.append(spectral_norm(nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)))
        self.net = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


class ModuleEMA:
    """EMA wrapper for the trainable refiner only."""

    def __init__(self, module: nn.Module, half_life: int = 10_000):
        self.shadow = copy.deepcopy(module).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)
        self.half_life = int(half_life)

    @torch.no_grad()
    def update(self, module: nn.Module, batch_size: int) -> None:
        decay = 0.5 ** (batch_size / self.half_life)
        for shadow_parameter, parameter in zip(
            self.shadow.parameters(), module.parameters()
        ):
            shadow_parameter.mul_(decay).add_(parameter.detach(), alpha=1.0 - decay)
        for shadow_buffer, buffer in zip(self.shadow.buffers(), module.buffers()):
            shadow_buffer.copy_(buffer)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.shadow.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.shadow.load_state_dict(state)


def count_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def load_baseline_generator(path: str | Path, device: str) -> Generator:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    baseline = build_baseline_256_generator().to(device).eval()
    state = checkpoint.get("G_ema_state") or checkpoint.get("G_state")
    if state is None:
        raise RuntimeError("Baseline checkpoint has neither G_ema_state nor G_state")
    baseline.load_state_dict(state)
    for parameter in baseline.parameters():
        parameter.requires_grad_(False)
    return baseline


def load_refiner(
    path: str | Path, device: str, *, use_ema: bool = True
) -> SuperResolutionRefiner:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if "meta" not in checkpoint or "refiner_config" not in checkpoint["meta"]:
        raise RuntimeError("Refiner checkpoint is missing meta.refiner_config")
    cfg = RefinerConfig.from_dict(checkpoint["meta"]["refiner_config"])
    refiner = SuperResolutionRefiner(cfg).to(device).eval()
    state_key = "refiner_ema_state" if use_ema and "refiner_ema_state" in checkpoint else "refiner_state"
    refiner.load_state_dict(checkpoint[state_key])
    return refiner


def load_refined_generator(
    baseline_path: str | Path,
    refiner_path: str | Path,
    device: str,
    *,
    use_ema: bool = True,
) -> RefinedGenerator:
    baseline = load_baseline_generator(baseline_path, device=device)
    refiner = load_refiner(refiner_path, device=device, use_ema=use_ema)
    return RefinedGenerator(baseline, refiner).to(device).eval()
