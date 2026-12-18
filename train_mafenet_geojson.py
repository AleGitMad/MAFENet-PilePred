#!/usr/bin/env python3
"""Train MAFENet jointly on DFC19 and the split WV3 GeoJSON dataset."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset.dfc_dataset import DFCDataset
from dataset.wv3_geojson_dataset import WV3GeoJSONDataset
from depth_anything_v2.dptnew import DepthAnythingV2
from util.loss import L1GradientLoss


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])
METRIC_KEYS = ("MAE", "rmse", "s1", "delta1")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/data/waste/volume-estimation/dfc19")
    parser.add_argument(
        "--geojson",
        default="/data/waste/volume-estimation/dataset/processed_dbgt_added/dataset_dual_split.geojson",
    )
    parser.add_argument(
        "--rgb-stats",
        default="/data/waste/volume-estimation/dataset/processed_dbgt_added/wv3_rgb_stats.json",
    )
    parser.add_argument("--output-dir", default="/data/waste/volume-estimation/output/mafenet/geojson_joint_dbgt_added")
    parser.add_argument("--encoder", choices=tuple(MODEL_CONFIGS), default="vitl")
    parser.add_argument("--pretrained-from", default="/home/dev/MAFENet/checkpoints/depth_anything_v2_vitl.pth")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--process-res", type=int, default=518)
    parser.add_argument("--crop-size", type=int, default=0)
    parser.add_argument(
        "--min-depth", type=float, default=-50.0,
        help="raw DSM/nDSM validity threshold; valid tiles are shifted to start at zero",
    )
    parser.add_argument("--max-depth", type=float, default=80.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--head-lr-multiplier", type=float, default=10.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-weight", type=float, default=0.25)
    parser.add_argument("--grad-scales", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--extra-dataset-weight", type=float, default=0.5)
    parser.add_argument("--sampling-mode", choices=("shuffle", "weighted"), default="shuffle")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--log-img-interval", type=int, default=200)
    parser.add_argument("--val-interval", type=int, default=1)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--save-weights-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for path in (args.data_root, args.geojson, args.rgb_stats):
        if not Path(path).exists():
            raise SystemExit(f"Required path not found: {path}")
    if not 0.0 < args.extra_dataset_weight < 1.0:
        raise SystemExit("extra_dataset_weight must be strictly between 0 and 1")
    if args.min_depth >= args.max_depth:
        raise SystemExit("min_depth must be smaller than max_depth")
    if args.process_res <= 0 or args.process_res % 14:
        raise SystemExit("process_res must be a positive multiple of 14")
    if args.crop_size > 0 and args.crop_size % 14:
        raise SystemExit("crop_size must be a multiple of 14 (or 0 to disable it)")
    if args.epochs < 1 or args.val_interval < 1 or args.save_interval < 1:
        raise SystemExit("epochs, val_interval, and save_interval must be positive")


def extract_state_dict(payload):
    if not isinstance(payload, dict):
        return payload
    for key in ("model_state_dict", "model", "state_dict"):
        if key in payload and isinstance(payload[key], dict):
            return payload[key]
    return payload


def clean_state_dict(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("base."):
            key = key[len("base.") :]
        cleaned[key] = value
    return cleaned


def load_weights(model, path: str, strict: bool) -> dict | None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = clean_state_dict(extract_state_dict(payload))
    incompatible = model.load_state_dict(state, strict=strict)
    if not strict:
        print(
            f"[*] Loaded {path} (missing={len(incompatible.missing_keys)}, "
            f"unexpected={len(incompatible.unexpected_keys)})"
        )
    else:
        print(f"[*] Loaded {path}")
    return payload if isinstance(payload, dict) else None


@torch.no_grad()
def init_head_bias(model, datasets, max_depth, weights, num_samples=100):
    weighted_mean = 0.0
    total_weight = 0.0
    for dataset, dataset_weight in zip(datasets, weights):
        value_sum = 0.0
        pixel_count = 0
        for index in range(min(num_samples, len(dataset))):
            sample = dataset[index]
            valid = sample["valid_mask"]
            if valid.any():
                value_sum += sample["ndsm"][valid].sum().item()
                pixel_count += valid.sum().item()
        if pixel_count:
            weighted_mean += dataset_weight * value_sum / pixel_count
            total_weight += dataset_weight
    if not total_weight:
        return
    mean_target = weighted_mean / total_weight
    probability = mean_target / max_depth
    probability = min(max(probability, 1e-4), 1.0 - 1e-4)
    bias = math.log(probability / (1.0 - probability))
    last_conv = model.depth_head.scratch.output_conv2[2]
    if last_conv.bias is not None:
        last_conv.bias.fill_(bias)
    print(f"[*] Head bias initialized to {bias:.4f} (weighted target mean={mean_target:.3f} m)")


@torch.no_grad()
def eval_depth(pred, target, valid_mask, zero_band=0.5, absolute_tolerance=0.5):
    valid_pred = pred[valid_mask]
    valid_target = target[valid_mask]
    if not valid_pred.numel():
        return {key: 0.0 for key in METRIC_KEYS}
    eps = 1e-6
    ratio = torch.maximum(
        valid_target / valid_pred.clamp_min(eps),
        valid_pred / valid_target.clamp_min(eps),
    )
    near_zero = valid_target < zero_band
    near_zero_ok = near_zero & ((valid_pred - valid_target).abs() < absolute_tolerance)
    diff = valid_pred - valid_target
    return {
        "MAE": diff.abs().mean().item(),
        "rmse": diff.square().mean().sqrt().item(),
        "s1": (near_zero_ok | (~near_zero & (ratio < 1.10))).float().mean().item(),
        "delta1": (near_zero_ok | (~near_zero & (ratio < 1.25))).float().mean().item(),
    }


def add_visuals(writer, prefix, rgb, target, prediction, valid, step, max_depth):
    mean = IMAGENET_MEAN.to(rgb.device).view(3, 1, 1)
    std = IMAGENET_STD.to(rgb.device).view(3, 1, 1)
    writer.add_image(f"{prefix}/1_rgb", (rgb[0] * std + mean).clamp(0, 1).cpu(), step)
    mask = valid[0].detach().cpu()
    for name, value in (("2_ndsm_gt", target[0]), ("3_ndsm_pred", prediction[0])):
        array = value.detach().float().cpu().numpy()
        normalized = np.clip(array / max_depth, 0.0, 1.0)
        color = torch.from_numpy(plt.get_cmap("turbo")(normalized)[..., :3]).permute(2, 0, 1).float()
        color[:, ~mask] = 0.0
        writer.add_image(f"{prefix}/{name}", color, step)


def format_metrics(metrics):
    return " ".join(f"{key}={metrics[key]:.4f}" for key in ("loss", *METRIC_KEYS))


def run_epoch(model, loader, criterion, device, args, train, optimizer=None, scheduler=None,
              scaler=None, amp_dtype=torch.float32, writer=None, epoch=1, prefix="train"):
    model.train(train)
    totals = {key: 0.0 for key in ("loss", *METRIC_KEYS)}
    count = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_index, batch in enumerate(tqdm(loader, desc=f"{prefix} epoch {epoch}")):
            rgb = batch["rgb"].to(device, non_blocking=True)
            target = batch["ndsm"].to(device, non_blocking=True)
            valid = batch["valid_mask"].to(device, non_blocking=True).bool()
            with autocast(dtype=amp_dtype, enabled=args.amp and device.type == "cuda"):
                prediction = model(rgb)
                loss = criterion(prediction, target, valid)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                scheduler.step()
            metrics = eval_depth(prediction, target, valid)
            totals["loss"] += loss.item()
            for key in METRIC_KEYS:
                totals[key] += metrics[key]
            count += 1
            step = (epoch - 1) * len(loader) + batch_index
            if train and batch_index % args.log_interval == 0:
                batch_metrics = {"loss": loss.item(), **metrics}
                tqdm.write(f"{prefix} [{batch_index}/{len(loader)}] {format_metrics(batch_metrics)}")
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                for key in METRIC_KEYS:
                    writer.add_scalar(f"train/{key}", metrics[key], step)
            if train and batch_index % args.log_img_interval == 0:
                add_visuals(writer, "train_vis", rgb, target, prediction, valid, step,
                            args.max_depth)
    averages = {key: value / max(count, 1) for key, value in totals.items()}
    if not train and count:
        add_visuals(writer, f"{prefix}_vis", rgb, target, prediction, valid, epoch,
                    args.max_depth)
        for key, value in averages.items():
            writer.add_scalar(f"{prefix}/{key}", value, epoch)
    return averages


def checkpoint(model, optimizer, scheduler, scaler, epoch, best, args):
    return {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
        "best_mae": best,
        "args": vars(args),
    }


def main() -> None:
    args = arguments()
    validate_args(args)
    if args.crop_size <= 0:
        args.crop_size = None
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "args.json").write_text(json.dumps(vars(args), indent=2))
    writer = SummaryWriter(output / "tb")

    dfc_train = DFCDataset(
        args.data_root, "train", args.process_res, True, args.crop_size,
        args.max_depth, args.min_depth,
    )
    dfc_val = DFCDataset(
        args.data_root, "val", args.process_res, False, args.crop_size,
        args.max_depth, args.min_depth,
    )
    common_wv3 = dict(
        geojson_path=args.geojson,
        stats_path=args.rgb_stats,
        process_res=args.process_res,
        crop_size=args.crop_size,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
    )
    wv3_train = WV3GeoJSONDataset(split="train", augment=True, **common_wv3)
    wv3_val = WV3GeoJSONDataset(split="val", augment=False, **common_wv3)
    joint_train = ConcatDataset((dfc_train, wv3_train))
    sampler = None
    if args.sampling_mode == "weighted":
        n_dfc, n_wv3 = len(dfc_train), len(wv3_train)
        sample_weights = [(1.0 - args.extra_dataset_weight) / n_dfc] * n_dfc
        sample_weights += [args.extra_dataset_weight / n_wv3] * n_wv3
        sampler = WeightedRandomSampler(
            sample_weights, len(joint_train), replacement=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
    loader_common = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    if args.num_workers > 0:
        loader_common["prefetch_factor"] = 4
    train_loader = DataLoader(
        joint_train,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=sampler is not None,
        **loader_common,
    )
    dfc_val_loader = DataLoader(dfc_val, shuffle=False, drop_last=False, **loader_common)
    wv3_val_loader = DataLoader(wv3_val, shuffle=False, drop_last=False, **loader_common)
    print(f"DFC19 train/val: {len(dfc_train)}/{len(dfc_val)} | WV3 train/val: {len(wv3_train)}/{len(wv3_val)}")
    print(f"Sampling: {args.sampling_mode}; WV3 joint validation weight={args.extra_dataset_weight:.3f}")

    model = DepthAnythingV2(**MODEL_CONFIGS[args.encoder], max_depth=args.max_depth)
    resume_payload = None
    if args.resume:
        resume_payload = load_weights(model, args.resume, strict=True)
    else:
        load_weights(model, args.pretrained_from, strict=False)
        init_head_bias(
            model, (dfc_train, wv3_train), args.max_depth,
            (1.0 - args.extra_dataset_weight, args.extra_dataset_weight),
        )
    if args.freeze_backbone:
        for parameter in model.pretrained.parameters():
            parameter.requires_grad = False
    model.to(device)

    backbone = [parameter for name, parameter in model.named_parameters()
                if parameter.requires_grad and name.startswith("pretrained.")]
    head = [parameter for name, parameter in model.named_parameters()
            if parameter.requires_grad and not name.startswith("pretrained.")]
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": args.lr})
    if head:
        groups.append({"params": head, "lr": args.lr * args.head_lr_multiplier})
    optimizer = AdamW(groups, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = args.warmup_epochs * len(train_loader)
    if warmup_steps:
        if warmup_steps >= total_steps:
            raise SystemExit("warmup_epochs must be smaller than epochs")
        scheduler = SequentialLR(
            optimizer,
            [LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
             CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps)],
            milestones=[warmup_steps],
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)
    criterion = L1GradientLoss(args.grad_weight, args.grad_scales, reduction="batch-based").to(device)
    use_bf16 = args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = GradScaler(enabled=args.amp and device.type == "cuda" and not use_bf16)

    start_epoch, best = 1, float("inf")
    if resume_payload and "optimizer_state_dict" in resume_payload and not args.freeze_backbone:
        try:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_payload:
                scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
            if scaler.is_enabled() and resume_payload.get("scaler_state_dict"):
                scaler.load_state_dict(resume_payload["scaler_state_dict"])
            start_epoch = int(resume_payload.get("epoch", 0)) + 1
            best = float(resume_payload.get("best_mae", best))
            print(f"[*] Resuming full training state at epoch {start_epoch}")
        except (ValueError, KeyError) as exc:
            print(f"[*] Resume contains weights only or incompatible optimizer groups: {exc}")

    stale = 0
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        train_metrics = run_epoch(
            model, train_loader, criterion, device, args, True, optimizer, scheduler,
            scaler, amp_dtype, writer, epoch, "train",
        )
        print(f"Epoch {epoch}: train {format_metrics(train_metrics)} ({time.time() - started:.1f}s)")
        if epoch % args.val_interval == 0:
            dfc_metrics = run_epoch(model, dfc_val_loader, criterion, device, args, False,
                                    scaler=scaler, amp_dtype=amp_dtype, writer=writer,
                                    epoch=epoch, prefix="val_dfc19")
            wv3_metrics = run_epoch(model, wv3_val_loader, criterion, device, args, False,
                                    scaler=scaler, amp_dtype=amp_dtype, writer=writer,
                                    epoch=epoch, prefix="val_wv3")
            joint_mae = ((1.0 - args.extra_dataset_weight) * dfc_metrics["MAE"]
                         + args.extra_dataset_weight * wv3_metrics["MAE"])
            print(f"Epoch {epoch}: val DFC19 {format_metrics(dfc_metrics)}")
            print(f"Epoch {epoch}: val WV3 {format_metrics(wv3_metrics)}")
            print(f"Epoch {epoch}: joint MAE={joint_mae:.4f}")
            writer.add_scalar("val/joint_mae", joint_mae, epoch)
            if joint_mae < best:
                best, stale = joint_mae, 0
                if args.save_weights_only:
                    torch.save(model.state_dict(), output / "best_weights.pth")
                else:
                    torch.save(checkpoint(model, optimizer, scheduler, scaler, epoch, best, args),
                               output / "best_model.pth")
                print(f"[*] Saved best model (joint MAE={best:.4f})")
            else:
                stale += 1
                print(f"No improvement for {stale} validation(s); best joint MAE={best:.4f}")
            if args.early_stop_patience and stale >= args.early_stop_patience:
                print("[*] Early stopping")
                break
        if epoch % args.save_interval == 0 and not args.save_weights_only:
            torch.save(checkpoint(model, optimizer, scheduler, scaler, epoch, best, args),
                       output / f"checkpoint_epoch_{epoch}.pth")
        writer.flush()
    writer.close()


if __name__ == "__main__":
    main()
