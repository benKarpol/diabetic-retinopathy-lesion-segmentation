from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from common import OUTPUT_ROOT, PROJECT_ROOT, ground_truth_path, image_path, load_rgb


FIGURE_ROOT = OUTPUT_ROOT / "figures"
FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
LESION_TITLES = {"MA": "Microaneurysms", "HE": "Haemorrhages", "EX": "Hard Exudates", "SE": "Soft Exudates"}
EXPERIMENT_NAMES = {
    "MA": "microaneurysms",
    "HE": "haemorrhages",
    "EX": "hard_exudates",
    "SE": "soft_exudates",
}


def _read_mask(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    if not path.is_file():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 0


def _output_relative(relative: str) -> Path:
    return OUTPUT_ROOT.joinpath(*relative.replace("\\", "/").split("/"))


def _make_qualitative_figures(summary: dict) -> list[str]:
    paths = []
    test_ids = summary["split"]["test_ids"]
    pred_root = _output_relative(summary["prediction_dir"])
    for lesion, title in LESION_TITLES.items():
        cases = []
        for image_id in test_ids:
            rgb = load_rgb(image_path(image_id, "test"))
            gt = _read_mask(ground_truth_path(image_id, lesion, "test"), rgb.shape[:2])
            pred = _read_mask(pred_root / f"{image_id}_{lesion}.png", rgb.shape[:2])
            if gt is None or pred is None:
                continue
            intersection = np.count_nonzero(gt & pred)
            denominator = np.count_nonzero(gt) + np.count_nonzero(pred)
            dice = 2 * intersection / denominator if denominator else 0.0
            cases.append((dice, image_id))
        if not cases:
            continue
        cases.sort()
        selected = [cases[-1], cases[len(cases) // 2], cases[0]]
        row_titles = ["Best", "Median", "Failure"]
        fig, axes = plt.subplots(3, 4, figsize=(18, 12), constrained_layout=True)
        for row, ((dice, image_id), label) in enumerate(zip(selected, row_titles)):
            rgb = load_rgb(image_path(image_id, "test"))
            gt = _read_mask(ground_truth_path(image_id, lesion, "test"), rgb.shape[:2])
            pred = _read_mask(pred_root / f"{image_id}_{lesion}.png", rgb.shape[:2])
            assert gt is not None and pred is not None
            tp = gt & pred
            fp = ~gt & pred
            fn = gt & ~pred
            overlay = (rgb.astype(np.float32) * 0.62).astype(np.uint8)
            overlay[tp] = (0, 210, 80)
            overlay[fp] = (235, 55, 55)
            overlay[fn] = (50, 125, 245)
            preview_size = (1600, int(1600 * rgb.shape[0] / rgb.shape[1]))
            axes[row, 0].imshow(Image.fromarray(rgb).resize(preview_size, Image.Resampling.BILINEAR))
            axes[row, 1].imshow(Image.fromarray(gt.astype(np.uint8) * 255).resize(preview_size, Image.Resampling.NEAREST), cmap="gray", vmin=0, vmax=255)
            axes[row, 2].imshow(Image.fromarray(pred.astype(np.uint8) * 255).resize(preview_size, Image.Resampling.NEAREST), cmap="gray", vmin=0, vmax=255)
            axes[row, 3].imshow(Image.fromarray(overlay).resize(preview_size, Image.Resampling.BILINEAR))
            axes[row, 0].set_ylabel(f"{label}\n{image_id}\nDice={dice:.4f}", fontsize=10)
            for col in range(4):
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
        for axis, title_text in zip(axes[0], ("Original", "Ground Truth", "Prediction", "Overlay: TP green, FP red, FN blue")):
            axis.set_title(title_text)
        fig.suptitle(f"{title}: qualitative error cases", fontsize=18)
        output = FIGURE_ROOT / f"qualitative_{lesion}.png"
        fig.savefig(output, dpi=250, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(output.relative_to(OUTPUT_ROOT)))
    return paths


def _make_qualitative_figures_v2() -> list[str]:
    """Part B.4: GT-present images only, selected by official per-image Dice (val-tuned threshold, mode chosen on VALIDATION).
    Colours: TP green, FP red, FN blue on the fundus image; GT/prediction panels white-on-black; MA dilated for display only."""
    import csv
    out_dir = OUTPUT_ROOT / "results"; fig_dir = out_dir / "figures"; fig_dir.mkdir(exist_ok=True)
    thr = json.loads((out_dir / "thresholds_v2.json").read_text())
    rows = list(csv.DictReader((out_dir / "official_test_per_image.csv").open()))
    paths = []
    for lesion, title in LESION_TITLES.items():
        mode = max(("sliding", "direct"), key=lambda m: thr[m][lesion]["val_macro_dice_at_threshold"])  # validation-based choice
        cases = sorted((float(r["Dice"]), r["image"]) for r in rows
                       if r["lesion"] == lesion and r["mode"] == mode and r["threshold_name"] == "val_tuned" and r["gt_present"] == "1")
        selected = [cases[-1], cases[len(cases) // 2], cases[0]]
        k = 3 if lesion == "MA" else 0
        def dil(m):
            return cv2.dilate(m.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool) if k else m
        fig, axes = plt.subplots(3, 4, figsize=(18, 12), constrained_layout=True)
        for row, ((dice, image_id), label) in enumerate(zip(selected, ("Best", "Median", "Failure"))):
            rgb = load_rgb(image_path(image_id, "test"))
            gt = _read_mask(ground_truth_path(image_id, lesion, "test"), rgb.shape[:2])
            pred = _read_mask(out_dir / "predictions" / mode / f"{image_id}_{lesion}.png", rgb.shape[:2])
            g, p = dil(gt), dil(pred)
            overlay = (rgb.astype(np.float32) * 0.7).astype(np.uint8)
            overlay[g & p] = (0, 220, 0); overlay[~g & p] = (255, 0, 0); overlay[g & ~p] = (0, 110, 255)
            size = (1600, int(1600 * rgb.shape[0] / rgb.shape[1]))
            R = lambda a, f: Image.fromarray(a).resize(size, f)
            axes[row, 0].imshow(R(rgb, Image.Resampling.BILINEAR))
            axes[row, 1].imshow(R((g * 255).astype(np.uint8), Image.Resampling.NEAREST), cmap="gray", vmin=0, vmax=255)
            axes[row, 2].imshow(R((p * 255).astype(np.uint8), Image.Resampling.NEAREST), cmap="gray", vmin=0, vmax=255)
            axes[row, 3].imshow(R(overlay, Image.Resampling.BILINEAR))
            axes[row, 0].set_ylabel(f"{label}\n{image_id}\nDice={dice:.3f}", fontsize=10)
            for c in range(4):
                axes[row, c].set_xticks([]); axes[row, c].set_yticks([])
        for a, t in zip(axes[0], ("Fundus image", "Ground truth", "Prediction", "Overlay: TP green, FP red, FN blue")):
            a.set_title(t)
        n = len(cases)
        fig.suptitle(f"{title} ({mode} inference, n={n} test images with GT)" + (" - masks dilated 3 px for display only" if k else ""), fontsize=16)
        output = fig_dir / f"qualitative_{lesion}.png"
        fig.savefig(output, dpi=200, bbox_inches="tight"); plt.close(fig)
        paths.append(str(output.relative_to(OUTPUT_ROOT)))
    return paths


def _make_agreement_figures() -> list[str]:
    summary_path = OUTPUT_ROOT / "clinical_validation_summary.json"
    if not summary_path.is_file():
        return []
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    paths = []
    for lesion in LESION_TITLES:
        pairs = [
            (row[lesion]["gt_area_mm2"], row[lesion]["pred_area_mm2"])
            for row in data["per_image"]
            if row[lesion]["gt_available"]
        ]
        if len(pairs) < 2:
            continue
        gt, pred = np.asarray(pairs, dtype=np.float64).T
        mean = (gt + pred) / 2
        difference = pred - gt
        bias = float(difference.mean())
        sd = float(difference.std(ddof=1))
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        upper = max(float(gt.max()), float(pred.max()))
        axes[0].scatter(gt, pred, s=28, alpha=0.75, color="#176b87", edgecolors="white", linewidths=0.4)
        axes[0].plot([0, upper], [0, upper], color="#c94c4c", linestyle="--", linewidth=1.2)
        axes[0].set(xlabel="Ground-truth area (mm²)", ylabel="Predicted area (mm²)", title=f"{LESION_TITLES[lesion]} area agreement")
        axes[0].grid(alpha=0.2)
        axes[1].scatter(mean, difference, s=28, alpha=0.75, color="#b06b28", edgecolors="white", linewidths=0.4)
        axes[1].axhline(bias, color="#176b87", linewidth=1.3, label=f"Bias = {bias:.4f}")
        axes[1].axhline(bias + 1.96 * sd, color="#c94c4c", linestyle="--", linewidth=1, label="95% limits")
        axes[1].axhline(bias - 1.96 * sd, color="#c94c4c", linestyle="--", linewidth=1)
        axes[1].set(xlabel="Mean of GT and predicted area (mm²)", ylabel="Predicted − GT (mm²)", title="Bland–Altman agreement")
        axes[1].legend(frameon=False)
        axes[1].grid(alpha=0.2)
        output = FIGURE_ROOT / f"area_agreement_{lesion}.png"
        fig.savefig(output, dpi=250, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(output.relative_to(OUTPUT_ROOT)))
    return paths


def _make_training_curves() -> list[str]:
    history_root = PROJECT_ROOT / "services" / "training_service" / "experiments"
    paths = []
    for lesion, experiment_name in EXPERIMENT_NAMES.items():
        candidates = sorted(history_root.rglob(f"*bestmix*{experiment_name}*metrics_history.csv"))
        if not candidates:
            continue
        source = candidates[-1]
        with source.open(newline="", encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        phases = {str(row.get("phase", "")).lower(): [] for row in rows}
        for row in rows:
            phase = str(row.get("phase", "")).lower()
            try:
                epoch = int(float(row["epoch"]))
                loss = float(row["loss"])
            except (KeyError, TypeError, ValueError):
                continue
            phases.setdefault(phase, []).append((epoch, loss, row))
        if not any(phases.values()):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
        for phase in ("train", "val", "validation"):
            values = phases.get(phase, [])
            if values:
                axes[0].plot([item[0] for item in values], [item[1] for item in values], label=phase.title(), linewidth=1.5)
        dice_key = next((key for key in rows[0] if key.lower().startswith("dice_") and experiment_name.split("_")[0] in key.lower()), None)
        val_values = phases.get("val", []) or phases.get("validation", [])
        if dice_key and val_values:
            valid_dice = []
            for epoch, _, row in val_values:
                try:
                    valid_dice.append((epoch, float(row[dice_key])))
                except (TypeError, ValueError):
                    pass
            if valid_dice:
                axes[1].plot([item[0] for item in valid_dice], [item[1] for item in valid_dice], color="#176b87", label="Validation Dice", linewidth=1.5)
        axes[0].set(title=f"{LESION_TITLES[lesion]} loss", xlabel="Epoch", ylabel="Loss")
        axes[1].set(title=f"{LESION_TITLES[lesion]} validation overlap", xlabel="Epoch", ylabel="Dice")
        for axis in axes:
            axis.grid(alpha=0.2)
            axis.legend(frameon=False)
        output = FIGURE_ROOT / f"training_curves_{lesion}.png"
        fig.savefig(output, dpi=250, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(output.relative_to(OUTPUT_ROOT)))
    return paths


def main_v2() -> dict[str, list[str]]:
    figures = {"qualitative": _make_qualitative_figures_v2()}
    (OUTPUT_ROOT / "results" / "figure_manifest.json").write_text(json.dumps(figures, indent=2), encoding="utf-8")
    return figures


def main() -> dict[str, list[str]]:
    official_summary = OUTPUT_ROOT / "official_test_summary.json"
    if not official_summary.is_file():
        raise FileNotFoundError("Run eval_official_test.py before generating figures")
    summary = json.loads(official_summary.read_text(encoding="utf-8"))
    figures = {
        "qualitative": _make_qualitative_figures(summary),
        "agreement": _make_agreement_figures(),
        "training_curves": _make_training_curves(),
    }
    (OUTPUT_ROOT / "figure_manifest.json").write_text(json.dumps(figures, indent=2), encoding="utf-8")
    return figures


if __name__ == "__main__":
    result = main_v2() if "--v2" in __import__("sys").argv else main()
    print(json.dumps({key: len(paths) for key, paths in result.items()}, indent=2))