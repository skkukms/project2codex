"""Train a conservative 256 -> 1024 refiner on the provided FFHQ train split."""
from __future__ import annotations

import argparse
import copy
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils
import yaml
from torch.utils.data import DataLoader

try:
    import wandb
    _HAS_WANDB = True
except ImportError:
    wandb = None
    _HAS_WANDB = False

from src.augment import diff_augment
from src.dataset import ZipImageDataset, infinite_loader
from src.refiner import (
    ModuleEMA,
    PatchDiscriminator,
    RefinedGenerator,
    RefinerConfig,
    SuperResolutionRefiner,
    count_parameters,
    load_baseline_generator,
)
from src.sr_losses import (
    charbonnier_loss,
    edge_l1_loss,
    patch_d_loss,
    patch_g_loss,
    patch_r1_penalty,
)


def load_config(path: Path) -> dict:
    with open(path) as file:
        return yaml.safe_load(file)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def snapshot_for_save(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: snapshot_for_save(item) for key, item in value.items()}
    if isinstance(value, list):
        return [snapshot_for_save(item) for item in value]
    if isinstance(value, tuple):
        return tuple(snapshot_for_save(item) for item in value)
    return copy.deepcopy(value)


def random_crop_batch(images: torch.Tensor, crop_size: int) -> torch.Tensor:
    _, _, height, width = images.shape
    if crop_size > height or crop_size > width:
        raise ValueError(
            f"crop_size={crop_size} exceeds dataset image shape {height}x{width}"
        )
    if crop_size == height and crop_size == width:
        return images
    crops = []
    for image in images:
        top = random.randint(0, height - crop_size)
        left = random.randint(0, width - crop_size)
        crops.append(image[:, top : top + crop_size, left : left + crop_size])
    return torch.stack(crops)


def downsample(images: torch.Tensor, factor: int) -> torch.Tensor:
    return F.interpolate(images, scale_factor=1.0 / factor, mode="area")


def set_requires_grad(module: torch.nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def scheduled_weight(maximum: float, images_seen: int, start: int, ramp: int) -> float:
    if maximum <= 0 or images_seen < start:
        return 0.0
    if ramp <= 0:
        return maximum
    progress = min(1.0, (images_seen - start) / ramp)
    return maximum * progress


def setup_wandb(cfg: dict, full_cfg: dict, run_id: str | None):
    if not _HAS_WANDB or cfg.get("mode", "online") == "disabled":
        return None, "disabled", None
    mode = cfg.get("mode", "online")
    if mode == "online" and cfg.get("login", True):
        env_name = cfg.get("api_key_env", "WANDB_API_KEY")
        api_key = os.environ.get(env_name)
        if api_key:
            wandb.login(key=api_key, relogin=False)
    kwargs = {
        "project": cfg.get("project", "ffhqgen-sr"),
        "name": cfg.get("name"),
        "mode": mode,
        "config": full_cfg,
    }
    if cfg.get("entity"):
        kwargs["entity"] = cfg["entity"]
    if run_id is not None:
        kwargs["id"] = run_id
        kwargs["resume"] = "must"
    run = wandb.init(**kwargs)
    return run, mode, run.id


@torch.no_grad()
def save_preview(
    baseline: torch.nn.Module,
    refiner: torch.nn.Module,
    sample_z: torch.Tensor,
    path: Path,
) -> None:
    baseline.eval()
    refiner.eval()
    images = []
    for z in sample_z.split(1):
        images.append(refiner(baseline(z)).cpu())
    grid = vutils.make_grid(torch.cat(images), nrow=2, padding=2, normalize=True, value_range=(-1, 1))
    vutils.save_image(grid, path)


def build_checkpoint(
    *,
    images_seen: int,
    step: int,
    refiner: SuperResolutionRefiner,
    refiner_ema: ModuleEMA,
    opt_refiner: torch.optim.Optimizer,
    discriminator: PatchDiscriminator | None,
    opt_discriminator: torch.optim.Optimizer | None,
    cfg: dict,
    wandb_run_id: str | None,
) -> dict:
    state = {
        "images_seen": images_seen,
        "step": step,
        "refiner_state": refiner.state_dict(),
        "refiner_ema_state": refiner_ema.state_dict(),
        "opt_refiner_state": opt_refiner.state_dict(),
        "wandb_run_id": wandb_run_id,
        "meta": {
            "refiner_config": asdict(refiner.cfg),
            "training_config": cfg["training"],
            "loss_config": cfg["losses"],
        },
    }
    if discriminator is not None and opt_discriminator is not None:
        state["discriminator_state"] = discriminator.state_dict()
        state["opt_discriminator_state"] = opt_discriminator.state_dict()
    return snapshot_for_save(state)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--init-refiner", type=Path, default=None)
    parser.add_argument("--total-images", type=int, default=None)
    args = parser.parse_args()
    if args.resume is not None and args.init_refiner is not None:
        raise SystemExit("Use either --resume or --init-refiner, not both.")

    cfg = load_config(args.config)
    train_cfg = cfg["training"]
    loss_cfg = cfg["losses"]
    if args.total_images is not None:
        train_cfg["total_images"] = args.total_images
    set_seed(int(train_cfg["seed"]))
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = "cuda" if torch.cuda.is_available() else "cpu"

    baseline = load_baseline_generator(cfg["base_ckpt"], device=device)
    refiner = SuperResolutionRefiner(RefinerConfig.from_dict(cfg["refiner"])).to(device)
    if args.init_refiner is not None:
        initial = torch.load(args.init_refiner, map_location=device, weights_only=False)
        state = initial.get("refiner_ema_state", initial["refiner_state"])
        refiner.load_state_dict(state)
        print(f"Initialized refiner from {args.init_refiner}")
    refiner_ema = ModuleEMA(refiner, half_life=int(train_cfg["ema_half_life"]))
    refiner_ema.shadow.to(device)

    adv_max = float(loss_cfg.get("adversarial_weight", 0.0))
    discriminator = PatchDiscriminator().to(device) if adv_max > 0 else None
    lr_refiner = float(train_cfg["lr_refiner"])
    opt_refiner = torch.optim.Adam(
        refiner.parameters(),
        lr=lr_refiner,
        betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
    )
    opt_discriminator = None
    if discriminator is not None:
        opt_discriminator = torch.optim.Adam(
            discriminator.parameters(),
            lr=float(train_cfg["lr_discriminator"]),
            betas=(float(train_cfg["beta1"]), float(train_cfg["beta2"])),
        )

    dataset = ZipImageDataset(train_cfg["train_zip"], flip=bool(train_cfg["flip"]))
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=device == "cuda",
        persistent_workers=int(train_cfg["num_workers"]) > 0,
        prefetch_factor=2 if int(train_cfg["num_workers"]) > 0 else None,
        drop_last=True,
    )
    inf_loader = infinite_loader(loader)

    run_dir = Path(cfg["out"]["run_dir"])
    sample_dir = run_dir / "samples"
    run_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(exist_ok=True)
    images_seen = 0
    step = 0
    wandb_run_id = None

    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        refiner.load_state_dict(checkpoint["refiner_state"])
        refiner_ema.load_state_dict(checkpoint["refiner_ema_state"])
        opt_refiner.load_state_dict(checkpoint["opt_refiner_state"])
        if discriminator is not None and "discriminator_state" in checkpoint:
            discriminator.load_state_dict(checkpoint["discriminator_state"])
            opt_discriminator.load_state_dict(checkpoint["opt_discriminator_state"])
        images_seen = int(checkpoint.get("images_seen", 0))
        step = int(checkpoint.get("step", 0))
        wandb_run_id = checkpoint.get("wandb_run_id")
        print(f"Resumed from {args.resume}")
    for group in opt_refiner.param_groups:
        group["lr"] = lr_refiner
    if opt_discriminator is not None:
        for group in opt_discriminator.param_groups:
            group["lr"] = float(train_cfg["lr_discriminator"])

    run, wandb_mode, wandb_run_id = setup_wandb(
        cfg.get("wandb", {}), cfg, wandb_run_id
    )
    sample_gen = torch.Generator(device="cpu").manual_seed(int(train_cfg["sample_seed"]))
    sample_z = torch.randn(int(train_cfg["sample_n"]), 512, generator=sample_gen).to(device)

    base_params = count_parameters(baseline)
    refiner_params = count_parameters(refiner)
    print(f"Baseline G: {base_params / 1e6:.3f}M frozen params")
    print(f"Refiner: {refiner_params / 1e6:.3f}M trainable params")
    print(f"Composed G: {(base_params + refiner_params) / 1e6:.3f}M params")
    if base_params + refiner_params >= 40_000_000:
        raise ValueError("Composed Generator must remain under 40M parameters")

    total_images = int(train_cfg["total_images"])
    crop_size = int(train_cfg["crop_size"])
    if crop_size % 4 != 0:
        raise ValueError("training.crop_size must be divisible by 4")
    ckpt_every = int(train_cfg["ckpt_every"])
    log_every = int(train_cfg["log_every"])
    last_ckpt = images_seen
    started = time.perf_counter()

    while images_seen < total_images:
        real = next(inf_loader).to(device, non_blocking=True)
        target = random_crop_batch(real, crop_size)
        low = downsample(target, factor=4)
        target_512 = downsample(target, factor=2)

        prediction, aux = refiner.forward_with_aux(low)
        l_reconstruction = charbonnier_loss(prediction, target)
        l_intermediate = charbonnier_loss(aux["image_512"], target_512)
        l_edges = edge_l1_loss(prediction, target)
        l_consistency = charbonnier_loss(downsample(prediction, factor=4), low)
        l_refiner = (
            float(loss_cfg["reconstruction_weight"]) * l_reconstruction
            + float(loss_cfg["intermediate_weight"]) * l_intermediate
            + float(loss_cfg["edge_weight"]) * l_edges
            + float(loss_cfg["consistency_weight"]) * l_consistency
        )

        adv_weight = scheduled_weight(
            adv_max,
            images_seen,
            int(loss_cfg.get("adversarial_start_images", 0)),
            int(loss_cfg.get("adversarial_ramp_images", 0)),
        )
        l_adv = prediction.new_zeros(())
        l_generated_consistency = prediction.new_zeros(())
        l_discriminator = prediction.new_zeros(())
        d_real_mean = 0.0
        d_fake_mean = 0.0
        if discriminator is not None and adv_weight > 0:
            with torch.no_grad():
                z = torch.randn(real.size(0), 512, device=device)
                generated_low = random_crop_batch(baseline(z), crop_size // 4)
            generated_high = refiner(generated_low)
            augmented_real = diff_augment(target, train_cfg.get("augment", ""))
            augmented_fake = diff_augment(generated_high.detach(), train_cfg.get("augment", ""))
            d_real = discriminator(augmented_real)
            d_fake = discriminator(augmented_fake)
            l_discriminator = patch_d_loss(d_real, d_fake)
            opt_discriminator.zero_grad(set_to_none=True)
            l_discriminator.backward()
            r1_every = int(loss_cfg.get("r1_lazy_every", 0))
            if r1_every > 0 and (step + 1) % r1_every == 0:
                l_r1 = r1_every * patch_r1_penalty(
                    discriminator,
                    diff_augment(target.float(), train_cfg.get("augment", "")),
                    gamma=float(loss_cfg.get("r1_gamma", 1.0)),
                )
                l_r1.backward()
            torch.nn.utils.clip_grad_norm_(
                discriminator.parameters(), float(train_cfg["grad_clip_discriminator"])
            )
            opt_discriminator.step()
            d_real_mean = float(d_real.mean().item())
            d_fake_mean = float(d_fake.mean().item())

            set_requires_grad(discriminator, False)
            l_adv = patch_g_loss(
                discriminator(diff_augment(generated_high, train_cfg.get("augment", "")))
            )
            l_generated_consistency = charbonnier_loss(
                downsample(generated_high, factor=4), generated_low
            )
            l_refiner = (
                l_refiner
                + adv_weight * l_adv
                + float(loss_cfg.get("generated_consistency_weight", 0.0))
                * l_generated_consistency
            )
            set_requires_grad(discriminator, True)

        opt_refiner.zero_grad(set_to_none=True)
        l_refiner.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                refiner.parameters(), float(train_cfg["grad_clip_refiner"])
            )
        )
        opt_refiner.step()
        refiner_ema.update(refiner, real.size(0))
        images_seen += real.size(0)
        step += 1

        if step % log_every == 0:
            elapsed = max(time.perf_counter() - started, 1e-6)
            log = {
                "images_seen": images_seen,
                "throughput/imgs_per_sec": images_seen / elapsed,
                "loss/refiner_total": float(l_refiner.item()),
                "loss/reconstruction": float(l_reconstruction.item()),
                "loss/intermediate_512": float(l_intermediate.item()),
                "loss/edges": float(l_edges.item()),
                "loss/consistency": float(l_consistency.item()),
                "loss/adversarial": float(l_adv.item()),
                "loss/generated_consistency": float(l_generated_consistency.item()),
                "loss/discriminator": float(l_discriminator.item()),
                "adversarial/weight": adv_weight,
                "D_out/real_mean": d_real_mean,
                "D_out/fake_mean": d_fake_mean,
                "grad_norm/refiner": grad_norm,
                "residual/rms_512": float(aux["residual_rms_512"].item()),
                "residual/rms_1024": float(aux["residual_rms_1024"].item()),
            }
            if wandb_mode != "disabled":
                wandb.log(log, step=step)
            else:
                print(
                    f"step={step} imgs={images_seen} "
                    f"recon={l_reconstruction.item():.4f} "
                    f"edge={l_edges.item():.4f} adv_w={adv_weight:.5f}"
                )

        if images_seen - last_ckpt >= ckpt_every:
            checkpoint = build_checkpoint(
                images_seen=images_seen,
                step=step,
                refiner=refiner,
                refiner_ema=refiner_ema,
                opt_refiner=opt_refiner,
                discriminator=discriminator,
                opt_discriminator=opt_discriminator,
                cfg=cfg,
                wandb_run_id=wandb_run_id,
            )
            checkpoint_path = run_dir / f"ckpt_{images_seen:09d}.pt"
            sample_path = sample_dir / f"grid_{images_seen:09d}.png"
            torch.save(checkpoint, checkpoint_path)
            save_preview(baseline, refiner_ema.shadow, sample_z, sample_path)
            if wandb_mode != "disabled":
                wandb.log({"samples/grid": wandb.Image(str(sample_path))}, step=step)
            print(f"[ckpt+grid] {checkpoint_path.name} / {sample_path.name}")
            last_ckpt = images_seen

    final = build_checkpoint(
        images_seen=images_seen,
        step=step,
        refiner=refiner,
        refiner_ema=refiner_ema,
        opt_refiner=opt_refiner,
        discriminator=discriminator,
        opt_discriminator=opt_discriminator,
        cfg=cfg,
        wandb_run_id=wandb_run_id,
    )
    torch.save(final, run_dir / "final.pt")
    if run is not None:
        run.finish()


if __name__ == "__main__":
    main()
