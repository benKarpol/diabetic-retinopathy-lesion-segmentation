from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from common import (
    LESIONS,
    OUTPUT_ROOT,
    get_train_validation_ids,
    ground_truth_path,
    image_path,
    load_ground_truth,
    load_rgb,
)


DISC_DIAMETER_MM = 1.8
EVALUATED_LESIONS = ("MA", "HE", "EX", "SE")


def _icc_absolute_agreement(reference: np.ndarray, predicted: np.ndarray) -> float:
    if len(reference) < 2:
        return float("nan")
    values = np.column_stack((reference, predicted)).astype(np.float64)
    subject_count, rater_count = values.shape
    grand_mean = values.mean()
    subject_means = values.mean(axis=1)
    rater_means = values.mean(axis=0)
    ms_subject = rater_count * np.sum((subject_means - grand_mean) ** 2) / (subject_count - 1)
    ms_rater = subject_count * np.sum((rater_means - grand_mean) ** 2) / (rater_count - 1)
    residuals = values - subject_means[:, None] - rater_means[None, :] + grand_mean
    ms_error = np.sum(residuals**2) / ((subject_count - 1) * (rater_count - 1))
    denominator = ms_subject + (rater_count - 1) * ms_error + rater_count * (ms_rater - ms_error) / subject_count
    return float((ms_subject - ms_error) / denominator) if denominator else float("nan")


def _agreement_metrics(reference: list[float], predicted: list[float]) -> dict[str, float]:
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    differences = pred - ref
    bias = float(differences.mean()) if len(differences) else float("nan")
    sd = float(differences.std(ddof=1)) if len(differences) > 1 else float("nan")
    return {
        "mae": float(np.mean(np.abs(differences))) if len(differences) else float("nan"),
        "rmse": float(np.sqrt(np.mean(differences**2))) if len(differences) else float("nan"),
        "icc_a1": _icc_absolute_agreement(ref, pred),
        "bias": bias,
        "loa_lower": bias - 1.96 * sd if math.isfinite(sd) else float("nan"),
        "loa_upper": bias + 1.96 * sd if math.isfinite(sd) else float("nan"),
        "n": int(len(ref)),
    }


def _component_count(mask: np.ndarray) -> int:
    connectivity_8 = np.ones((3, 3), dtype=np.uint8)
    return int(ndimage.label(mask.astype(bool), structure=connectivity_8)[1])


def _read_fovea_coordinates(path: Path) -> dict[str, tuple[float, float]]:
    aliases = {
        "image_id": {"image_id", "image", "imagename", "imagenumber", "imageno", "filename", "id"},
        "x": {"x", "xcoord", "xcoordinate", "foveax", "foveaxcoord", "foveacenterx", "foveacenterxcoordinate", "foveaxcoordinate"},
        "y": {"y", "ycoord", "ycoordinate", "foveay", "foveaycoord", "foveacentery", "foveacenterycoordinate", "foveaycoordinate"},
    }

    def normalize(value: str) -> str:
        return re.sub(r"[^a-z0-9]", "", value.lower())

    if path.suffix.lower() in {".xlsx", ".xls"}:
        import pandas as pd

        table = pd.read_excel(path)
        fieldnames = list(table.columns)
        source_rows = table.to_dict(orient="records")
    else:
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            fieldnames = reader.fieldnames or []
            source_rows = list(reader)
    if not fieldnames:
        raise ValueError("Fovea annotation file must have a header row")
    normalized = {normalize(str(name)): name for name in fieldnames}
    selected = {}
    for field, names in aliases.items():
        match = next((normalized[name] for name in names if name in normalized), None)
        if match is None:
            raise ValueError("Fovea annotation file needs image ID, fovea x, and fovea y columns")
        selected[field] = match
    coordinates = {}
    for row in source_rows:
        raw_image_id = Path(str(row[selected["image_id"]]).strip()).stem
        x_value = str(row[selected["x"]]).strip()
        y_value = str(row[selected["y"]]).strip()
        if not raw_image_id or not x_value or not y_value:
            continue
        try:
            x_coordinate = float(x_value)
            y_coordinate = float(y_value)
        except (TypeError, ValueError):
            continue
        match = re.fullmatch(r"(?i)(idrid_)(\d+)", raw_image_id)
        if match:
            image_id = f"IDRiD_{int(match.group(2))}"
        else:
            image_id = raw_image_id
        coordinates[image_id] = (x_coordinate, y_coordinate)
    return coordinates


def _fovea_validation(path: Path | None, test_ids: list[str]) -> dict:
    if path is None or not path.is_file():
        return {
            "status": "not_evaluated",
            "reason": "Official IDRiD Part C fovea-center coordinate CSV was not found or supplied.",
            "coordinate_csv": str(path) if path else None,
        }
    coordinates = _read_fovea_coordinates(path)
    errors = {"old_1.25_DD": [], "corrected_2.5_DD_plus_vertical": []}
    missing = []
    for image_id in test_ids:
        if image_id not in coordinates:
            missing.append(image_id)
            continue
        od_path = ground_truth_path(image_id, "OD", "test")
        od_mask = cv2.imread(str(od_path), cv2.IMREAD_GRAYSCALE)
        if od_mask is None:
            missing.append(f"{image_id}:OD_GT")
            continue
        od_binary = od_mask > 0
        od_y, od_x = np.nonzero(od_binary)
        if not len(od_x):
            missing.append(f"{image_id}:empty_OD_GT")
            continue
        center_x = float(od_x.mean())
        center_y = float(od_y.mean())
        radius = math.sqrt(float(od_binary.sum()) / math.pi)
        image_width = od_binary.shape[1]
        laterality_sign = 1.0 if center_x < image_width / 2 else -1.0
        gt_x, gt_y = coordinates[image_id]
        estimates = {
            "old_1.25_DD": (center_x + laterality_sign * 2.5 * radius, center_y + 0.5 * radius),
            "corrected_2.5_DD_plus_vertical": (center_x + laterality_sign * 5.0 * radius, center_y + 0.7 * radius),
        }
        diameter = 2 * radius
        for name, (estimate_x, estimate_y) in estimates.items():
            error = math.hypot(estimate_x - gt_x, estimate_y - gt_y)
            errors[name].append((error, error / diameter if diameter else float("nan")))
    return {
        "status": "evaluated" if any(errors.values()) else "not_evaluated",
        "coordinate_csv": str(path),
        "n_test_images": len(test_ids),
        "n_scored": max((len(values) for values in errors.values()), default=0),
        "missing_ids": missing,
        "results": {
            name: {
                "mean_px": float(np.mean([item[0] for item in values])) if values else None,
                "sd_px": float(np.std([item[0] for item in values], ddof=1)) if len(values) > 1 else None,
                "median_px": float(np.median([item[0] for item in values])) if values else None,
                "mean_DD": float(np.mean([item[1] for item in values])) if values else None,
                "sd_DD": float(np.std([item[1] for item in values], ddof=1)) if len(values) > 1 else None,
                "median_DD": float(np.median([item[1] for item in values])) if values else None,
            }
            for name, values in errors.items()
        },
    }


def _filter_min_size(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    """Drop 8-connected components smaller than min_pixels (applied identically to GT and prediction)."""
    if min_pixels <= 1:
        return mask.astype(bool)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]


def run(fovea_csv: Path | None = None, mode: str = "direct", min_area_mm2: float = 0.0) -> dict:
    """Quantification on ROI-masked v2 predictions (results/predictions/<mode>). min_area_mm2=0 -> raw counts."""
    out_dir = OUTPUT_ROOT / "results"
    pred_root = out_dir / "predictions" / mode
    test_ids = sorted(p.stem for p in (OUTPUT_ROOT.parent / "data" / "1. Original Images" / "b. Testing Set").glob("*.jpg"))
    tag = f"{mode}_min{min_area_mm2:g}mm2"
    paired: dict[str, dict[str, list[float]]] = {
        lesion: {"area_gt": [], "area_pred": [], "count_gt": [], "count_pred": []}
        for lesion in EVALUATED_LESIONS
    }
    per_image = []
    missing_by_lesion = {}

    for image_id in test_ids:
        rgb = load_rgb(image_path(image_id, "test"))
        od_gt = load_ground_truth(image_id, "OD", "test", rgb.shape[:2])
        if od_gt is None or not od_gt.any():
            raise RuntimeError(f"Optic-disc ground truth unavailable for physical-area scaling: {image_id}")
        radius = math.sqrt(float(od_gt.sum()) / math.pi)
        disc_diameter_px = 2 * radius
        mm_per_pixel = DISC_DIAMETER_MM / disc_diameter_px
        image_entry = {"image_id": image_id, "disc_diameter_px": disc_diameter_px}

        for lesion in EVALUATED_LESIONS:
            gt = load_ground_truth(image_id, lesion, "test", rgb.shape[:2])
            pred_path = pred_root / f"{image_id}_{lesion}.png"
            if not pred_path.is_file():
                raise FileNotFoundError(f"Official thresholded prediction missing: {pred_path}")
            pred_gray = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
            if pred_gray is None:
                raise OSError(f"Could not read prediction: {pred_path}")
            pred = pred_gray > 127
            gt_available = gt is not None
            if gt is None:
                gt = np.zeros(rgb.shape[:2], dtype=np.uint8)
            min_px = int(math.ceil(min_area_mm2 / mm_per_pixel**2)) if min_area_mm2 > 0 else 0
            gt = _filter_min_size(gt, min_px).astype(np.uint8)
            pred = _filter_min_size(pred, min_px)
            gt_area = float(gt.sum()) * mm_per_pixel**2
            pred_area = float(pred.sum()) * mm_per_pixel**2
            gt_count = _component_count(gt)
            pred_count = _component_count(pred)
            image_entry[lesion] = {
                "gt_available": gt_available,
                "gt_area_mm2": gt_area,
                "pred_area_mm2": pred_area,
                "gt_component_count": gt_count,
                "pred_component_count": pred_count,
            }
            missing_by_lesion[lesion] = missing_by_lesion.get(lesion, 0) + int(not gt_available)
            if gt_available:
                paired[lesion]["area_gt"].append(gt_area)
                paired[lesion]["area_pred"].append(pred_area)
                paired[lesion]["count_gt"].append(float(gt_count))
                paired[lesion]["count_pred"].append(float(pred_count))
        per_image.append(image_entry)

    metrics = {}
    metric_rows = []
    for lesion, data in paired.items():
        area_stats = _agreement_metrics(data["area_gt"], data["area_pred"])
        count_stats = _agreement_metrics(data["count_gt"], data["count_pred"])
        metrics[lesion] = {"area_mm2": area_stats, "component_count": count_stats}
        for metric_name, result in (("Area (mm^2)", area_stats), ("Component count", count_stats)):
            metric_rows.append({"lesion": lesion, "quantity": metric_name, **result})

    sensitivity = []
    for assumed_diameter in (1.62, 1.8, 1.98):
        scale_ratio = (assumed_diameter / DISC_DIAMETER_MM) ** 2
        sensitivity.append(
            {
                "assumed_OD_diameter_mm": assumed_diameter,
                "area_scale_factor": scale_ratio,
                "area_error_percent": (scale_ratio - 1.0) * 100.0,
            }
        )

    fovea = _fovea_validation(fovea_csv, test_ids)
    result = {
        "area_calibration": "GT optic-disc equivalent-area diameter, reference diameter 1.8 mm; mm_per_pixel = 1.8 / OD_diameter_px",
        "test_images": len(test_ids),
        "missing_gt_count": missing_by_lesion,
        "fovea_validation": fovea,
        "agreement": metrics,
        "sensitivity": sensitivity,
        "per_image": per_image,
    }
    (out_dir / f"clinical_validation_summary_{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / f"clinical_quantification_{tag}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    lines = [
        "# Clinical Validation",
        "",
        "## Fovea Localization",
        "",
    ]
    if fovea["status"] != "evaluated":
        lines.extend([f"Not evaluated: {fovea['reason']}", ""])
    else:
        lines.extend(
            [
                "| Heuristic | Mean ± SD (px) | Median (px) | Mean ± SD (DD) | Median (DD) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for name, item in fovea["results"].items():
            lines.append(
                f"| {name} | {item['mean_px']:.2f} ± {item['sd_px']:.2f} | {item['median_px']:.2f} | "
                f"{item['mean_DD']:.4f} ± {item['sd_DD']:.4f} | {item['median_DD']:.4f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Lesion Quantification",
            "",
            "Physical area uses the equivalent-area diameter of the **ground-truth optic disc** and a reference disc diameter of 1.8 mm. This isolates lesion segmentation agreement from optic-disc scale-estimation error. Component counts use 8-connected components. Missing lesion GT is excluded from paired agreement metrics and is recorded in the JSON summary.",
            "",
            "MAE is mean absolute predicted-minus-GT error; RMSE is the square root of mean squared error. ICC(A,1) is the two-way absolute-agreement, single-measure intraclass correlation. Bland–Altman bias is mean(predicted − GT); 95% limits of agreement are bias ± 1.96 sample SD of the paired differences.",
            "",
            "| Lesion | Quantity | n | MAE | RMSE | ICC(A,1) | Bland–Altman bias | 95% limits of agreement |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in metric_rows:
        lines.append(
            f"| {row['lesion']} | {row['quantity']} | {row['n']} | {row['mae']:.4f} | {row['rmse']:.4f} | "
            f"{row['icc_a1']:.4f} | {row['bias']:.4f} | [{row['loa_lower']:.4f}, {row['loa_upper']:.4f}] |"
        )
    lines.extend(
        [
            "",
            "## OD Diameter Sensitivity",
            "",
            "Area scales with the square of the assumed optic-disc diameter.",
            "",
            "| Assumed OD diameter (mm) | Area scale factor | Area error |",
            "|---:|---:|---:|",
        ]
    )
    for item in sensitivity:
        lines.append(
            f"| {item['assumed_OD_diameter_mm']:.2f} | {item['area_scale_factor']:.4f} | {item['area_error_percent']:+.1f}% |"
        )
    lines.extend(["", "Detailed per-image records: `clinical_validation_summary.json`."])
    (out_dir / f"clinical_validation_results_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate fovea localization and lesion quantification")
    parser.add_argument(
        "--fovea-annotations",
        "--fovea-csv",
        dest="fovea_annotations",
        type=Path,
        help="Official IDRiD Part C CSV/XLSX with image ID, fovea x, and fovea y columns",
    )
    args = parser.parse_args()
    for m in ("direct", "sliding"):
        for ms in (0.0, 0.001):
            run(args.fovea_annotations, m, ms)
    print(json.dumps({"fovea_status": output["fovea_validation"]["status"], "missing_gt": output["missing_gt_count"]}, indent=2))