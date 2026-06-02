"""Losses for paired SR pretraining and optional adversarial refinement."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def charbonnier_loss(
    prediction: torch.Tensor, target: torch.Tensor, eps: float = 1e-3
) -> torch.Tensor:
    return ((prediction - target).square() + eps * eps).sqrt().mean()


def edge_l1_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_dx = prediction[:, :, :, 1:] - prediction[:, :, :, :-1]
    pred_dy = prediction[:, :, 1:, :] - prediction[:, :, :-1, :]
    target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
    target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy)


def patch_d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    return F.softplus(-d_real).mean() + F.softplus(d_fake).mean()


def patch_g_loss(d_fake: torch.Tensor) -> torch.Tensor:
    return F.softplus(-d_fake).mean()


def patch_r1_penalty(
    discriminator: nn.Module, real: torch.Tensor, gamma: float
) -> torch.Tensor:
    x = real.detach().requires_grad_(True)
    score = discriminator(x).sum()
    (gradient,) = torch.autograd.grad(score, x, create_graph=True)
    return (gamma / 2.0) * gradient.square().flatten(1).sum(dim=1).mean()
