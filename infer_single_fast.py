#!/usr/bin/env python3
"""Inferenza MAFENet e confronto RGB/predizione/ground truth."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose

from dataset.vkitti2 import normalize_dsm_min_zero
from depth_anything_v2.dptnew import DepthAnythingV2
from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize


DEFAULT_IMAGE = Path("/data/waste/volume-estimation/dfc19/val/rgb/OMA_391_024.tif")
DEFAULT_GROUND_TRUTH = Path(
    "/data/waste/volume-estimation/dfc19/val/dsm/OMA_391_024.tif"
)
DEFAULT_CHECKPOINT = Path(
    "/data/waste/volume-estimation/output/dfc19/models/200/"
    "280426_1807_200epochs_best.pth"
)
DEFAULT_OUTPUT = Path("/home/dev/MAFENet/OMA_391_024_rgb_pred_gt.png")

MODEL_CONFIGS = {
    "vitl": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    }
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--max-depth", type=float, default=100.0)
    parser.add_argument(
        "--vis-max-depth",
        type=float,
        default=30.0,
        help="Massimo della scala colore condivisa tra predizione e GT",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Per esempio: cuda, cuda:1 oppure cpu",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
        help="Precisione AMP su CUDA; float32 disattiva AMP",
    )
    parser.add_argument(
        "--save-npy",
        action="store_true",
        help="Salva anche la predizione metrica float32 accanto alla PNG",
    )
    return parser.parse_args()


def load_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    # mmap evita di copiare subito in RAM anche l'optimizer del checkpoint (circa 4 GB).
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Formato checkpoint non supportato: {type(checkpoint).__name__}")

    state_dict = checkpoint.get("model_state_dict", checkpoint.get("model", checkpoint))
    if not isinstance(state_dict, dict):
        raise TypeError("Il checkpoint non contiene uno state_dict valido")
    if state_dict and all(key.startswith("module.") for key in state_dict):
        state_dict = {key.removeprefix("module."): value for key, value in state_dict.items()}
    return state_dict


def restore_training_output_head(model: DepthAnythingV2) -> None:
    """Ripristina la testa usata per addestrare il checkpoint di aprile 2026.

    Quel training usava Softplus e produceva direttamente altezze in metri.
    Il dptnew.py attuale usa invece Sigmoid * max_depth: i layer non hanno
    parametri diversi e lo state_dict viene caricato senza errori, ma l'output
    risulta erroneamente saturato vicino a 100 m.
    """
    model.depth_head.scratch.output_conv2[-1] = nn.Softplus()
    model.max_depth = 1.0


def preprocess(image_bgr: np.ndarray, input_size: int) -> torch.Tensor:
    transform = Compose(
        [
            Resize(
                width=input_size,
                height=input_size,
                resize_target=False,
                keep_aspect_ratio=True,
                ensure_multiple_of=14,
                resize_method="lower_bound",
                image_interpolation_method=cv2.INTER_CUBIC,
            ),
            NormalizeImage(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
            PrepareForNet(),
        ]
    )
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) / 255.0
    tensor = transform({"image": image_rgb})["image"]
    return torch.from_numpy(tensor).unsqueeze(0)


def colorize_turbo(depth: np.ndarray, max_depth: float) -> np.ndarray:
    """Replica la palette turbo di train_ndsm_geojson_20260922.py."""
    normalized = np.clip(depth / max_depth, 0.0, 1.0)
    return (plt.get_cmap("turbo")(normalized)[..., :3] * 255.0).round().astype(np.uint8)


def save_comparison(
    output_path: Path,
    image_rgb: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    vis_max_depth: float,
) -> None:
    """Salva RGB, predizione e GT con la stessa scala colore turbo."""
    figure, axes = plt.subplots(1, 3, figsize=(18, 6), constrained_layout=True)
    axes[0].imshow(image_rgb)
    axes[0].set_title("Immagine RGB")

    colored_prediction = axes[1].imshow(
        prediction, cmap="turbo", vmin=0.0, vmax=vis_max_depth
    )
    axes[1].set_title("Predizione MAFENet")
    axes[2].imshow(ground_truth, cmap="turbo", vmin=0.0, vmax=vis_max_depth)
    axes[2].set_title("Ground truth nDSM")

    for axis in axes:
        axis.axis("off")
    colorbar = figure.colorbar(
        colored_prediction, ax=axes[1:], orientation="horizontal", shrink=0.8, pad=0.04
    )
    colorbar.set_label("Altezza (m)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Immagine non trovata: {args.image}")
    if not args.ground_truth.is_file():
        raise FileNotFoundError(f"Ground truth non trovata: {args.ground_truth}")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint non trovato: {args.checkpoint}")
    if args.input_size <= 0 or args.max_depth <= 0 or args.vis_max_depth <= 0:
        raise ValueError(
            "--input-size, --max-depth e --vis-max-depth devono essere positivi"
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesto, ma non disponibile")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    raw_image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if raw_image is None:
        raise RuntimeError(f"OpenCV non riesce a leggere: {args.image}")
    original_height, original_width = raw_image.shape[:2]
    ground_truth = cv2.imread(str(args.ground_truth), cv2.IMREAD_ANYDEPTH)
    if ground_truth is None:
        raise RuntimeError(f"OpenCV non riesce a leggere: {args.ground_truth}")
    ground_truth = np.nan_to_num(ground_truth, nan=-1.0)
    ground_truth = normalize_dsm_min_zero(ground_truth)
    if ground_truth.shape != (original_height, original_width):
        raise ValueError(
            f"Dimensioni diverse: RGB={raw_image.shape[:2]}, GT={ground_truth.shape}"
        )

    model = DepthAnythingV2(**MODEL_CONFIGS["vitl"], max_depth=args.max_depth)
    model.load_state_dict(load_state_dict(args.checkpoint), strict=True)
    restore_training_output_head(model)
    model.to(device).eval()
    image = preprocess(raw_image, args.input_size).to(device, non_blocking=True)

    amp_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.amp_dtype]
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=amp_dtype, enabled=use_amp
    ):
        prediction = model(image)
        prediction = F.interpolate(
            prediction[:, None],
            (original_height, original_width),
            mode="bilinear",
            align_corners=True,
        )[0, 0]
        prediction = prediction.clamp(0.0, args.max_depth)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started

    depth = prediction.float().cpu().numpy()
    valid_mask = (ground_truth >= 0.0) & (ground_truth <= args.max_depth)
    error = depth[valid_mask] - ground_truth[valid_mask]
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error**2)))
    image_rgb = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)
    save_comparison(
        args.output, image_rgb, depth, ground_truth, args.vis_max_depth
    )
    if args.save_npy:
        np.save(args.output.with_suffix(".npy"), depth)

    print(f"Output: {args.output}")
    print(f"Predizione: min={depth.min():.3f} m, max={depth.max():.3f} m")
    print(
        f"Ground truth: min={ground_truth.min():.3f} m, "
        f"max={ground_truth.max():.3f} m"
    )
    print(f"MAE={mae:.3f} m, RMSE={rmse:.3f} m")
    print(f"Tempo rete: {elapsed:.3f} s su {device}")


if __name__ == "__main__":
    main()
