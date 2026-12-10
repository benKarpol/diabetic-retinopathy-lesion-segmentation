from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from .dataset import CLASS_INFO, IDRiDSegmentationDataset
from .model import build_model_from_config


CLASS_NAMES = [name for name, _, _ in CLASS_INFO]


@torch.no_grad()
def compute_metrics(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
    pred_bin = (pred >= threshold).float()
    target_bin = (target >= 0.5).float()

    dims = (0, 2, 3)
    intersection = (pred_bin * target_bin).sum(dim=dims)
    pred_sum = pred_bin.sum(dim=dims)
    target_sum = target_bin.sum(dim=dims)
    union = pred_sum + target_sum - intersection

    dice = (2.0 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)
    iou = (intersection + 1e-6) / (union + 1e-6)
    return dice, iou


@torch.no_grad()
def sliding_window_predict(
    model,
    images: torch.Tensor,
    window_size: int = 512,
    overlap: float = 0.5,
) -> torch.Tensor:
    b, _, h, w = images.shape
    if h <= window_size and w <= window_size:
        return model(images)

    stride = max(1, int(window_size * (1.0 - overlap)))
    y_starts = list(range(0, max(1, h - window_size + 1), stride))
    x_starts = list(range(0, max(1, w - window_size + 1), stride))
    if y_starts[-1] != h - window_size:
        y_starts.append(max(0, h - window_size))
    if x_starts[-1] != w - window_size:
        x_starts.append(max(0, w - window_size))

    pred_sum = torch.zeros((b, len(CLASS_NAMES), h, w), device=images.device)
    pred_count = torch.zeros((b, 1, h, w), device=images.device)

    for y in y_starts:
        for x in x_starts:
            patch = images[:, :, y : y + window_size, x : x + window_size]
            out = model(patch)
            pred_sum[:, :, y : y + window_size, x : x + window_size] += out
            pred_count[:, :, y : y + window_size, x : x + window_size] += 1.0

    return pred_sum / pred_count.clamp_min(1.0)


@torch.no_grad()
def predict_model(
    model,
    images: torch.Tensor,
    use_sliding_window: bool,
    sliding_window_size: int,
    sliding_window_overlap: float,
    use_tta: bool,
) -> torch.Tensor:
    if not use_tta:
        return (
            sliding_window_predict(model, images, window_size=sliding_window_size, overlap=sliding_window_overlap)
            if use_sliding_window
            else model(images)
        )

    preds = []
    variants = [
        (images, None),
        (torch.flip(images, dims=[3]), "h"),
        (torch.flip(images, dims=[2]), "v"),
    ]
    for variant, mode in variants:
        out = (
            sliding_window_predict(model, variant, window_size=sliding_window_size, overlap=sliding_window_overlap)
            if use_sliding_window
            else model(variant)
        )
        if mode == "h":
            out = torch.flip(out, dims=[3])
        elif mode == "v":
            out = torch.flip(out, dims=[2])
        preds.append(out)
    return torch.stack(preds, dim=0).mean(dim=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Attention U-Net on IDRiD test split")
    parser.add_argument("--root", type=str, default=".", help="Project root that contains data/")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--checkpoint-dir", type=str, default="")
    parser.add_argument("--checkpoint-pattern", type=str, default="fold_*/best_attunet_idrid.pt")
    parser.add_argument("--config", type=str, default="experiment_config.json")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-json", type=str, default="checkpoints/test_metrics.json")
    parser.add_argument("--tta", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        config = json.load(f)

    model_cfg = config.get("model", {})
    data_cfg = config.get("data", {})
    preprocessing_cfg = config.get("preprocessing", {})
    augmentation_cfg = config.get("augmentation", {})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = IDRiDSegmentationDataset(
        root_dir=args.root,
        split="test",
        patch_size=int(data_cfg.get("patch_size", 512)),
        patches_per_image=1,
        use_augmentation=False,
        lesion_focus_prob=float(data_cfg.get("lesion_focus_prob", 0.7)),
        preprocessing_config=preprocessing_cfg,
        augmentation_config=augmentation_cfg,
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    checkpoints: List[str] = []
    if args.checkpoint:
        checkpoints = [args.checkpoint]
    else:
        ckpt_dir = args.checkpoint_dir or str(Path(config.get("training", {}).get("save_dir", "checkpoints")))
        pattern = str(Path(ckpt_dir) / args.checkpoint_pattern)
        checkpoints = sorted(glob.glob(pattern))

    if not checkpoints:
        raise RuntimeError("No checkpoints found. Use --checkpoint or provide --checkpoint-dir with matching pattern.")

    models = []
    for ckpt_path in checkpoints:
        model = build_model_from_config(model_cfg).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        models.append(model)

    use_sliding_window = bool(data_cfg.get("use_sliding_window_eval", False))
    sliding_window_size = int(data_cfg.get("sliding_window_size", 512))
    sliding_window_overlap = float(data_cfg.get("sliding_window_overlap", 0.5))

    dice_sum = torch.zeros(len(CLASS_NAMES), device=device)
    iou_sum = torch.zeros(len(CLASS_NAMES), device=device)
    n = 0

    total_steps = len(test_loader)
    last_pct = -1
    for step, batch in enumerate(test_loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)

        ensemble_preds = []
        for model in models:
            pred = predict_model(
                model,
                images,
                use_sliding_window=use_sliding_window,
                sliding_window_size=sliding_window_size,
                sliding_window_overlap=sliding_window_overlap,
                use_tta=args.tta,
            )
            ensemble_preds.append(pred)
        preds = torch.stack(ensemble_preds, dim=0).mean(dim=0)

        dice, iou = compute_metrics(preds, targets)
        dice_sum += dice
        iou_sum += iou
        n += 1

        pct = int((step / max(1, total_steps)) * 100)
        if pct != last_pct:
            print(f"\rTest progress: {pct:3d}%", end="", flush=True)
            last_pct = pct

    print()

    dice_avg = (dice_sum / max(1, n)).detach().cpu().numpy()
    iou_avg = (iou_sum / max(1, n)).detach().cpu().numpy()

    metrics: Dict[str, Dict[str, float]] = {}
    for idx, class_name in enumerate(CLASS_NAMES):
        metrics[class_name] = {
            "dice": float(dice_avg[idx]),
            "iou": float(iou_avg[idx]),
        }

    print("Per-class test metrics:")
    for class_name in CLASS_NAMES:
        dsc = 100.0 * metrics[class_name]["dice"]
        iou_val = 100.0 * metrics[class_name]["iou"]
        print(f"  {class_name}: Dice={dsc:.2f}% | IoU={iou_val:.2f}%")

    overall_dice = sum(v["dice"] for v in metrics.values()) / len(metrics)
    overall_iou = sum(v["iou"] for v in metrics.values()) / len(metrics)
    print(f"Overall: Dice={overall_dice * 100.0:.2f}% | IoU={overall_iou * 100.0:.2f}%")

    save_path = Path(args.save_json)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoints": checkpoints,
        "ensemble_size": len(checkpoints),
        "tta": bool(args.tta),
        "n_test_images": n,
        "per_class": metrics,
        "overall": {"dice": overall_dice, "iou": overall_iou},
    }
    with save_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved metrics JSON to {save_path}")


if __name__ == "__main__":
    main()

