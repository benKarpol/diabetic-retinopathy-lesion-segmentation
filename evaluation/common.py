from __future__ import annotations

import math
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
IMAGE_ROOT = DATA_ROOT / "1. Original Images"
GROUND_TRUTH_ROOT = DATA_ROOT / "2. All Segmentation Groundtruths"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints" / "standard"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
TRAINING_ROOT = PROJECT_ROOT / "services" / "training_service"

LESIONS = {
    "MA": {"checkpoint": "MA_best.pt", "gt_folder": "1. Microaneurysms", "channel": 0},
    "HE": {"checkpoint": "HE_best.pt", "gt_folder": "2. Haemorrhages", "channel": 1},
    "EX": {"checkpoint": "EX_best.pt", "gt_folder": "3. Hard Exudates", "channel": 2},
    "SE": {"checkpoint": "SE_best.pt", "gt_folder": "4. Soft Exudates", "channel": 3},
    "OD": {"checkpoint": "OD_best.pt", "gt_folder": "5. Optic Disc", "channel": 4},
}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def hardware_info(device: torch.device) -> dict[str, str]:
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(device)
    elif device.type == "mps":
        gpu = "Apple Metal Performance Shaders"
    else:
        gpu = "None"
    return {
        "gpu": gpu,
        "cpu": platform.processor() or platform.uname().processor or platform.uname().machine,
        "platform": platform.platform(),
        "torch": torch.__version__,
    }


def get_train_validation_ids(seed: int = 42, val_ratio: float = 0.2) -> tuple[list[str], list[str]]:
    sys.path.insert(0, str(TRAINING_ROOT))
    from core.dataset import make_train_val_datasets

    train_dataset, val_dataset = make_train_val_datasets(
        root_dir=PROJECT_ROOT,
        val_ratio=val_ratio,
        seed=seed,
        patch_size=512,
        patches_per_image=1,
        resize_eval_to_patch=False,
    )
    source = val_dataset.source
    val_ids = [source.samples[index].image_path.stem for index in val_dataset.keep]
    train_ids = [source.samples[index].image_path.stem for index in train_dataset.keep]
    if set(train_ids) & set(val_ids):
        raise RuntimeError("Image-level training and validation split contains overlap")
    return train_ids, val_ids


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def preprocess_idrid_roi(
    image_rgb: np.ndarray,
    apply_clahe: bool = True,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 12, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        x, y, width, height = 0, 0, image_rgb.shape[1], image_rgb.shape[0]
    else:
        x, y, width, height = cv2.boundingRect(max(contours, key=cv2.contourArea))
    roi = image_rgb[y : y + height, x : x + width].copy()
    if apply_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        roi[:, :, 1] = clahe.apply(roi[:, :, 1])
    return roi, (x, y, width, height)


def training_image_tensor(image_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
    resized = cv2.resize(image_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1).copy()).float().div_(255.0).unsqueeze(0)
    return tensor.to(device)


@dataclass
class LoadedSpecialist:
    model: torch.nn.Module
    kind: str = "training_rgb"
    num_channels: int = 1
    threshold: float = 0.5
    use_clahe_preprocessing: bool = True
    outputs_logits: bool = True


def segmentation_probabilities(output: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
    if isinstance(output, tuple):
        output = output[0]
    return torch.sigmoid(output)


def full_image_probabilities(image_rgb: np.ndarray, loaded_model, device: torch.device) -> np.ndarray:
    roi, (x, y, width, height) = preprocess_idrid_roi(image_rgb)
    roi_probabilities = sliding_window_probabilities(roi, loaded_model, device)
    probabilities = np.zeros(image_rgb.shape[:2], dtype=np.float32)
    probabilities[y : y + height, x : x + width] = roi_probabilities
    return probabilities


def direct_image_probabilities(image_rgb: np.ndarray, loaded_model, device: torch.device) -> np.ndarray:
    roi, (x, y, width, height) = preprocess_idrid_roi(image_rgb)
    tensor = training_image_tensor(roi, device)
    with torch.inference_mode():
        output = loaded_model.model(tensor)
        probability = segmentation_probabilities(output)[0, 0].float().cpu().numpy()
    probabilities = np.zeros(image_rgb.shape[:2], dtype=np.float32)
    roi_probability = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
    probabilities[y : y + height, x : x + width] = roi_probability
    return np.clip(np.nan_to_num(probabilities, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def image_path(image_id: str, split: str) -> Path:
    split_name = "a. Training Set" if split == "train" else "b. Testing Set"
    return IMAGE_ROOT / split_name / f"{image_id}.jpg"


def ground_truth_path(image_id: str, lesion: str, split: str) -> Path:
    split_name = "a. Training Set" if split == "train" else "b. Testing Set"
    folder = LESIONS[lesion]["gt_folder"]
    return GROUND_TRUTH_ROOT / split_name / folder / f"{image_id}_{lesion}.tif"


def load_ground_truth(image_id: str, lesion: str, split: str, shape: tuple[int, int]) -> np.ndarray | None:
    path = ground_truth_path(image_id, lesion, split)
    if not path.exists():
        return None
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise OSError(f"Could not read ground-truth mask: {path}")
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 0).astype(np.uint8)


def load_specialist(lesion: str, device: torch.device):
    if lesion not in LESIONS:
        raise KeyError(f"Unknown specialist: {lesion}")
    sys.path.insert(0, str(PROJECT_ROOT))
    sys.path.insert(0, str(TRAINING_ROOT))
    from core.model import build_winning_model

    checkpoint = CHECKPOINT_ROOT / LESIONS[lesion]["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint_data.get(
        "model_state_dict",
        checkpoint_data.get("state_dict", checkpoint_data.get("model", checkpoint_data)),
    )
    if not isinstance(state_dict, dict) or not all(isinstance(value, torch.Tensor) for value in state_dict.values()):
        raise TypeError(f"Checkpoint does not contain a tensor state_dict: {checkpoint}")
    model_config = checkpoint_data.get("config", {}).get("model")
    model = build_winning_model(lesion, encoder_weights=None, model_config=model_config)
    cleaned = {key.removeprefix("module."): value for key, value in state_dict.items()}
    target_keys = set(model.state_dict())
    if set(cleaned) != target_keys:
        stripped_model_prefix = {
            key.removeprefix("model."): value
            for key, value in cleaned.items()
        }
        added_model_prefix = {
            (key if key.startswith("model.") else f"model.{key}"): value
            for key, value in cleaned.items()
        }
        candidates = [candidate for candidate in (stripped_model_prefix, added_model_prefix) if set(candidate) == target_keys]
        if not candidates:
            missing = sorted(target_keys - set(cleaned))[:8]
            unexpected = sorted(set(cleaned) - target_keys)[:8]
            raise RuntimeError(
                f"Checkpoint keys do not match {lesion} training architecture; "
                f"missing={missing}, unexpected={unexpected}"
            )
        cleaned = candidates[0]
    model.load_state_dict(cleaned, strict=True)
    model.to(device).eval()
    return LoadedSpecialist(model=model, outputs_logits=model_config is not None)


def _window_starts(dimension: int, window: int, stride: int) -> list[int]:
    starts = list(range(0, dimension - window + 1, stride))
    last = dimension - window
    if starts[-1] != last:
        starts.append(last)
    return starts


def sliding_window_probabilities(
    image_rgb: np.ndarray,
    loaded_model,
    device: torch.device,
    window: int = 512,
    stride: int = 256,
) -> np.ndarray:
    """Run full-resolution inference with equal-weight mean probability blending."""
    height, width = image_rgb.shape[:2]
    padded_height = max(window, math.ceil(max(0, height - window) / stride) * stride + window)
    padded_width = max(window, math.ceil(max(0, width - window) / stride) * stride + window)
    pad_mode = "reflect" if min(height, width) > 1 else "edge"
    padded = np.pad(
        image_rgb,
        ((0, padded_height - height), (0, padded_width - width), (0, 0)),
        mode=pad_mode,
    )
    probability_sum = np.zeros((padded_height, padded_width), dtype=np.float32)
    weight_sum = np.zeros((padded_height, padded_width), dtype=np.uint16)
    coordinates = [
        (top, left)
        for top in _window_starts(padded_height, window, stride)
        for left in _window_starts(padded_width, window, stride)
    ]
    batch_size = 2
    for batch_start in range(0, len(coordinates), batch_size):
        batch_coordinates = coordinates[batch_start : batch_start + batch_size]
        tensors = [training_image_tensor(padded[top : top + window, left : left + window], device) for top, left in batch_coordinates]
        batch = torch.cat(tensors, dim=0)
        with torch.inference_mode():
            output = loaded_model.model(batch)
            probabilities = segmentation_probabilities(output)[:, 0].float().cpu().numpy()
        for (top, left), patch_probabilities in zip(batch_coordinates, probabilities):
            probability_sum[top : top + window, left : left + window] += patch_probabilities
            weight_sum[top : top + window, left : left + window] += 1

    blended = probability_sum / np.maximum(weight_sum, 1)
    blended = np.nan_to_num(blended, nan=0.0, posinf=1.0, neginf=0.0)
    blended = np.clip(blended, 0.0, 1.0)
    return blended[:height, :width]


def pixel_metrics(
    target: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    compute_aupr: bool = True,
) -> dict[str, float]:
    truth = target.astype(bool, copy=False).ravel()
    scores = probability.astype(np.float32, copy=False).ravel()
    scores = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    scores = np.clip(scores, 0.0, 1.0)
    predicted = scores >= threshold
    true_positive = int(np.count_nonzero(predicted & truth))
    false_positive = int(np.count_nonzero(predicted & ~truth))
    false_negative = int(np.count_nonzero(~predicted & truth))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    dice = 2 * true_positive / (2 * true_positive + false_positive + false_negative) if 2 * true_positive + false_positive + false_negative else 0.0
    iou = true_positive / (true_positive + false_positive + false_negative) if true_positive + false_positive + false_negative else 0.0
    aupr = float(average_precision_score(truth, scores)) if compute_aupr and np.any(truth) else 0.0
    return {
        "AUPR": aupr,
        "Dice": dice,
        "IoU": iou,
        "Precision": precision,
        "Recall": recall,
        "tp": float(true_positive),
        "fp": float(false_positive),
        "fn": float(false_negative),
    }