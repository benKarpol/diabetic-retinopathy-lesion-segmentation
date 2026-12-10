from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


CLASS_INFO = [
    ("MA", "1. Microaneurysms", "_MA.tif"),
    ("HE", "2. Haemorrhages", "_HE.tif"),
    ("EX", "3. Hard Exudates", "_EX.tif"),
    ("SE", "4. Soft Exudates", "_SE.tif"),
    ("OD", "5. Optic Disc", "_OD.tif"),
]
CLASS_TO_INDEX = {name: idx for idx, (name, _, _) in enumerate(CLASS_INFO)}


def _safe_read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _safe_read_mask(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros((1, 1), dtype=np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return np.zeros((1, 1), dtype=np.uint8)
    return (mask > 0).astype(np.uint8)


def roi_crop(image: np.ndarray, masks: np.ndarray, threshold: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return image, masks

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return image[y : y + h, x : x + w], masks[:, y : y + h, x : x + w]


def apply_clahe_green_channel(image: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
    green = image[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    image = image.copy()
    image[:, :, 1] = clahe.apply(green)
    return image


def resize_image_and_masks(image: np.ndarray, masks: np.ndarray, size: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    resized_masks = []
    for c in range(masks.shape[0]):
        resized = cv2.resize(masks[c], (size, size), interpolation=cv2.INTER_NEAREST)
        resized_masks.append((resized > 0).astype(np.uint8))
    return image, np.stack(resized_masks, axis=0)


def _rotate_and_scale(image: np.ndarray, masks: np.ndarray, angle: float, scale: float) -> Tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    image_aug = cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    masks_aug = []
    for c in range(masks.shape[0]):
        m = cv2.warpAffine(
            masks[c],
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        masks_aug.append((m > 0).astype(np.uint8))
    return image_aug, np.stack(masks_aug, axis=0)


def augment_image_and_masks(
    image: np.ndarray,
    masks: np.ndarray,
    rotation_range: Tuple[float, float] = (-15.0, 15.0),
    scale_range: Tuple[float, float] = (0.9, 1.1),
    gaussian_noise_sigma: float = 0.01,
    gaussian_noise_prob: float = 0.5,
    horizontal_flip_prob: float = 0.5,
    vertical_flip_prob: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    if random.random() < horizontal_flip_prob:
        image = np.flip(image, axis=1).copy()
        masks = np.flip(masks, axis=2).copy()

    if random.random() < vertical_flip_prob:
        image = np.flip(image, axis=0).copy()
        masks = np.flip(masks, axis=1).copy()

    angle = random.uniform(rotation_range[0], rotation_range[1])
    scale = random.uniform(scale_range[0], scale_range[1])
    image, masks = _rotate_and_scale(image, masks, angle, scale)

    if random.random() < gaussian_noise_prob:
        sigma_px = max(0.0, float(gaussian_noise_sigma)) * 255.0
        noise = np.random.normal(0, sigma_px, size=image.shape).astype(np.float32)
        image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return image, masks


@dataclass
class IDRiDSample:
    image_path: Path
    mask_paths: Dict[str, Path]


class IDRiDSegmentationDataset(Dataset):
    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        patch_size: int = 512,
        patch_sizes: Sequence[int] | None = None,
        patch_size_probs: Sequence[float] | None = None,
        patches_per_image: int = 16,
        use_augmentation: bool = True,
        resize_eval_to_patch: bool = True,
        lesion_focus_prob: float = 0.7,
        lesion_target_prob: float = 0.8,
        lesion_target_classes: Sequence[str] | None = None,
        lesion_target_class_probs: Sequence[float] | None = None,
        preprocessing_config: Dict | None = None,
        augmentation_config: Dict | None = None,
    ) -> None:
        super().__init__()
        self.root_dir = Path(root_dir)
        self.split = split.lower()
        self.patch_size = patch_size
        self.patch_sizes = [int(v) for v in (patch_sizes or [patch_size])]
        if patch_size_probs is None:
            self.patch_size_probs = [1.0] * len(self.patch_sizes)
        else:
            self.patch_size_probs = [float(v) for v in patch_size_probs]
        if len(self.patch_sizes) != len(self.patch_size_probs):
            raise ValueError("patch_sizes and patch_size_probs must have equal length")

        self.patches_per_image = patches_per_image
        self.use_augmentation = use_augmentation
        self.resize_eval_to_patch = resize_eval_to_patch
        self.lesion_focus_prob = lesion_focus_prob
        self.lesion_target_prob = lesion_target_prob

        target_classes = list(lesion_target_classes or ["MA", "HE", "EX", "SE"])
        self.target_class_indices: List[int] = []
        for cls_name in target_classes:
            if cls_name not in CLASS_TO_INDEX:
                raise ValueError(f"Unknown lesion_target_class '{cls_name}'. Valid values: {list(CLASS_TO_INDEX.keys())}")
            self.target_class_indices.append(CLASS_TO_INDEX[cls_name])

        if lesion_target_class_probs is None:
            self.target_class_probs = [1.0] * len(self.target_class_indices)
        else:
            self.target_class_probs = [float(v) for v in lesion_target_class_probs]
            if len(self.target_class_probs) != len(self.target_class_indices):
                raise ValueError("lesion_target_class_probs length must match lesion_target_classes")

        preprocessing_config = preprocessing_config or {}
        self.roi_threshold = int(preprocessing_config.get("roi_threshold", 12))
        self.apply_clahe = bool(preprocessing_config.get("apply_clahe", True))
        self.clahe_clip_limit = float(preprocessing_config.get("clahe_clip_limit", 2.0))
        self.clahe_grid_size = int(preprocessing_config.get("clahe_grid_size", 8))

        augmentation_config = augmentation_config or {}
        self.rotation_range = tuple(augmentation_config.get("rotation_range", [-15.0, 15.0]))
        self.scale_range = tuple(augmentation_config.get("scale_range", [0.9, 1.1]))
        self.gaussian_noise_sigma = float(augmentation_config.get("gaussian_noise_sigma", 0.01))
        self.gaussian_noise_prob = float(augmentation_config.get("gaussian_noise_prob", 0.5))
        self.horizontal_flip_prob = float(augmentation_config.get("horizontal_flip_prob", 0.5))
        self.vertical_flip_prob = float(augmentation_config.get("vertical_flip_prob", 0.5))
        self.small_lesion_patch_prob = float(augmentation_config.get("small_lesion_patch_prob", 0.6))
        self.small_patch_max_size = int(augmentation_config.get("small_patch_max_size", 256))

        self.samples = self._build_index()
        if len(self.samples) == 0:
            raise RuntimeError(f"No samples found for split '{split}'")

    def _build_index(self) -> List[IDRiDSample]:
        image_folder = self.root_dir / "data" / "1. Original Images"
        mask_folder = self.root_dir / "data" / "2. All Segmentation Groundtruths"

        if self.split in {"train", "val"}:
            img_dir = image_folder / "a. Training Set"
            gt_dir = mask_folder / "a. Training Set"
        elif self.split == "test":
            img_dir = image_folder / "b. Testing Set"
            gt_dir = mask_folder / "b. Testing Set"
        else:
            raise ValueError("split must be one of: train, val, test")

        image_paths = sorted(p for p in img_dir.glob("*.jpg"))
        samples: List[IDRiDSample] = []

        for img_path in image_paths:
            image_id = img_path.stem
            per_class_paths: Dict[str, Path] = {}
            for class_short, class_folder, suffix in CLASS_INFO:
                per_class_paths[class_short] = gt_dir / class_folder / f"{image_id}{suffix}"
            samples.append(IDRiDSample(image_path=img_path, mask_paths=per_class_paths))

        return samples

    def present_vector(self, index: int) -> torch.Tensor:
        """1.0 where the GT annotation FILE exists for the class, else 0.0 (missing != negative)."""
        sample = self.samples[index]
        return torch.tensor([1.0 if sample.mask_paths[c].exists() else 0.0 for c, _, _ in CLASS_INFO])

    def __len__(self) -> int:
        if self.split == "train":
            return len(self.samples) * self.patches_per_image
        return len(self.samples)

    def _load_full_sample(self, index: int) -> Tuple[np.ndarray, np.ndarray]:
        sample = self.samples[index]
        image = _safe_read_image(sample.image_path)

        masks = []
        for class_short, _, _ in CLASS_INFO:
            mask = _safe_read_mask(sample.mask_paths[class_short])
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask = (mask > 0).astype(np.uint8)
            masks.append(mask)

        masks_arr = np.stack(masks, axis=0)
        image, masks_arr = roi_crop(image, masks_arr, threshold=self.roi_threshold)
        if self.apply_clahe:
            image = apply_clahe_green_channel(
                image,
                clip_limit=self.clahe_clip_limit,
                grid_size=self.clahe_grid_size,
            )
        return image, masks_arr

    def _extract_patch(self, image: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h, w = image.shape[:2]
        size = int(random.choices(self.patch_sizes, weights=self.patch_size_probs, k=1)[0])
        target_mask_sum = masks[self.target_class_indices].sum() if self.target_class_indices else 0
        if target_mask_sum > 0 and random.random() < self.small_lesion_patch_prob:
            small_sizes = [s for s in self.patch_sizes if s <= self.small_patch_max_size]
            if small_sizes:
                size = random.choice(small_sizes)

        if h < size or w < size:
            pad_h = max(0, size - h)
            pad_w = max(0, size - w)
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
            masks = np.pad(masks, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
            h, w = image.shape[:2]

        focused_crop_selected = False
        if random.random() < self.lesion_target_prob and self.target_class_indices:
            present_classes = [idx for idx in self.target_class_indices if masks[idx].sum() > 0]
            if present_classes:
                present_weights = [self.target_class_probs[self.target_class_indices.index(idx)] for idx in present_classes]
                class_idx = int(random.choices(present_classes, weights=present_weights, k=1)[0])
                ys, xs = np.where(masks[class_idx] > 0)
                idx = random.randint(0, len(xs) - 1)
                cx, cy = xs[idx], ys[idx]
                x1 = np.clip(cx - size // 2, 0, w - size)
                y1 = np.clip(cy - size // 2, 0, h - size)
                focused_crop_selected = True

        if not focused_crop_selected and random.random() < self.lesion_focus_prob and masks[:4].sum() > 0:
            ys, xs = np.where(masks[:4].sum(axis=0) > 0)
            idx = random.randint(0, len(xs) - 1)
            cx, cy = xs[idx], ys[idx]
            x1 = np.clip(cx - size // 2, 0, w - size)
            y1 = np.clip(cy - size // 2, 0, h - size)
        else:
            x1 = random.randint(0, w - size)
            y1 = random.randint(0, h - size)

        patch_img = image[y1 : y1 + size, x1 : x1 + size]
        patch_masks = masks[:, y1 : y1 + size, x1 : x1 + size]
        return patch_img, patch_masks

    def _to_tensor(self, image: np.ndarray, masks: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        image_t = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        masks_t = torch.from_numpy(masks.astype(np.float32))
        return image_t, masks_t

    def __getitem__(self, index: int):
        if self.split == "train":
            img_index = index % len(self.samples)
            image, masks = self._load_full_sample(img_index)
            image, masks = self._extract_patch(image, masks)
            if self.use_augmentation:
                image, masks = augment_image_and_masks(
                    image,
                    masks,
                    rotation_range=self.rotation_range,
                    scale_range=self.scale_range,
                    gaussian_noise_sigma=self.gaussian_noise_sigma,
                    gaussian_noise_prob=self.gaussian_noise_prob,
                    horizontal_flip_prob=self.horizontal_flip_prob,
                    vertical_flip_prob=self.vertical_flip_prob,
                )
            image, masks = resize_image_and_masks(image, masks, size=self.patch_size)
            image_t, masks_t = self._to_tensor(image, masks)
            return {
                "image": image_t,
                "mask": masks_t,
                "id": self.samples[img_index].image_path.stem,
                "present": self.present_vector(img_index),
            }

        image, masks = self._load_full_sample(index)
        if self.resize_eval_to_patch:
            image, masks = resize_image_and_masks(image, masks, size=self.patch_size)
        image_t, masks_t = self._to_tensor(image, masks)
        return {
            "image": image_t,
            "mask": masks_t,
            "id": self.samples[index].image_path.stem,
            "present": self.present_vector(index),
        }


def make_train_val_datasets(
    root_dir: str | Path,
    val_ratio: float = 0.2,
    seed: int = 42,
    patch_size: int = 512,
    patch_sizes: Sequence[int] | None = None,
    patch_size_probs: Sequence[float] | None = None,
    patches_per_image: int = 16,
    resize_eval_to_patch: bool = True,
    lesion_focus_prob: float = 0.7,
    lesion_target_prob: float = 0.8,
    lesion_target_classes: Sequence[str] | None = None,
    lesion_target_class_probs: Sequence[float] | None = None,
    preprocessing_config: Dict | None = None,
    augmentation_config: Dict | None = None,
) -> Tuple[Dataset, Dataset]:
    base = IDRiDSegmentationDataset(
        root_dir=root_dir,
        split="train",
        patch_size=patch_size,
        patch_sizes=patch_sizes,
        patch_size_probs=patch_size_probs,
        patches_per_image=patches_per_image,
        use_augmentation=True,
        lesion_focus_prob=lesion_focus_prob,
        lesion_target_prob=lesion_target_prob,
        lesion_target_classes=lesion_target_classes,
        lesion_target_class_probs=lesion_target_class_probs,
        preprocessing_config=preprocessing_config,
        augmentation_config=augmentation_config,
    )

    indices = list(range(len(base.samples)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split_idx = max(1, int(len(indices) * (1.0 - val_ratio)))
    train_indices = set(indices[:split_idx])
    val_indices = set(indices[split_idx:])

    class FilteredDataset(Dataset):
        def __init__(self, source: IDRiDSegmentationDataset, keep_indices: Sequence[int], train_mode: bool):
            self.source = source
            self.keep = sorted(keep_indices)
            self.train_mode = train_mode

        def __len__(self) -> int:
            if self.train_mode:
                return len(self.keep) * self.source.patches_per_image
            return len(self.keep)

        def __getitem__(self, idx: int):
            if self.train_mode:
                src_idx = self.keep[idx % len(self.keep)]
                image, masks = self.source._load_full_sample(src_idx)
                image, masks = self.source._extract_patch(image, masks)
                if self.source.use_augmentation:
                    image, masks = augment_image_and_masks(
                        image,
                        masks,
                        rotation_range=self.source.rotation_range,
                        scale_range=self.source.scale_range,
                        gaussian_noise_sigma=self.source.gaussian_noise_sigma,
                        gaussian_noise_prob=self.source.gaussian_noise_prob,
                        horizontal_flip_prob=self.source.horizontal_flip_prob,
                        vertical_flip_prob=self.source.vertical_flip_prob,
                    )
                image, masks = resize_image_and_masks(image, masks, size=self.source.patch_size)
                image_t, masks_t = self.source._to_tensor(image, masks)
                return {"image": image_t, "mask": masks_t, "id": self.source.samples[src_idx].image_path.stem, "present": self.source.present_vector(src_idx)}

            src_idx = self.keep[idx]
            image, masks = self.source._load_full_sample(src_idx)
            image, masks = resize_image_and_masks(image, masks, size=self.source.patch_size)
            image_t, masks_t = self.source._to_tensor(image, masks)
            return {"image": image_t, "mask": masks_t, "id": self.source.samples[src_idx].image_path.stem, "present": self.source.present_vector(src_idx)}

    train_ds = FilteredDataset(base, train_indices, train_mode=True)

    val_base = IDRiDSegmentationDataset(
        root_dir=root_dir,
        split="train",
        patch_size=patch_size,
        patch_sizes=[patch_size],
        patch_size_probs=[1.0],
        patches_per_image=1,
        use_augmentation=False,
        resize_eval_to_patch=resize_eval_to_patch,
        lesion_focus_prob=lesion_focus_prob,
        lesion_target_prob=lesion_target_prob,
        lesion_target_classes=lesion_target_classes,
        lesion_target_class_probs=lesion_target_class_probs,
        preprocessing_config=preprocessing_config,
        augmentation_config=augmentation_config,
    )
    val_ds = FilteredDataset(val_base, val_indices, train_mode=False)
    return train_ds, val_ds


def build_loaders(
    root_dir: str | Path,
    batch_size: int = 8,
    num_workers: int = 0,
    patch_size: int = 512,
    patch_sizes: Sequence[int] | None = None,
    patch_size_probs: Sequence[float] | None = None,
    patches_per_image: int = 16,
    resize_eval_to_patch: bool = True,
    val_ratio: float = 0.2,
    seed: int = 42,
    lesion_focus_prob: float = 0.7,
    lesion_target_prob: float = 0.8,
    lesion_target_classes: Sequence[str] | None = None,
    lesion_target_class_probs: Sequence[float] | None = None,
    preprocessing_config: Dict | None = None,
    augmentation_config: Dict | None = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds, val_ds = make_train_val_datasets(
        root_dir=root_dir,
        val_ratio=val_ratio,
        seed=seed,
        patch_size=patch_size,
        patch_sizes=patch_sizes,
        patch_size_probs=patch_size_probs,
        patches_per_image=patches_per_image,
        resize_eval_to_patch=resize_eval_to_patch,
        lesion_focus_prob=lesion_focus_prob,
        lesion_target_prob=lesion_target_prob,
        lesion_target_classes=lesion_target_classes,
        lesion_target_class_probs=lesion_target_class_probs,
        preprocessing_config=preprocessing_config,
        augmentation_config=augmentation_config,
    )
    test_ds = IDRiDSegmentationDataset(
        root_dir=root_dir,
        split="test",
        patch_size=patch_size,
        patch_sizes=[patch_size],
        patch_size_probs=[1.0],
        patches_per_image=1,
        use_augmentation=False,
        resize_eval_to_patch=resize_eval_to_patch,
        lesion_focus_prob=lesion_focus_prob,
        lesion_target_prob=lesion_target_prob,
        lesion_target_classes=lesion_target_classes,
        lesion_target_class_probs=lesion_target_class_probs,
        preprocessing_config=preprocessing_config,
        augmentation_config=augmentation_config,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1 if not resize_eval_to_patch else batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader

