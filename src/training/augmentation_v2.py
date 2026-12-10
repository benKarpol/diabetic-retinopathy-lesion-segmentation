"""
Enhanced augmentation pipeline using torchvision.transforms.v2.

Designed for retinal fundus image segmentation with a small dataset (81 images).
Heavy augmentations help regularize and prevent overfitting.

Uses torchvision v2 transforms which apply spatial transforms jointly to both
image and mask (via tv_tensors.Mask), preserving spatial consistency.
"""

import torch
import torchvision.transforms.v2 as v2
from torchvision import tv_tensors
import random


class _RandomApply(torch.nn.Module):
    """Apply a transform with probability p."""
    def __init__(self, transform, p=0.5):
        super().__init__()
        self.transform = transform
        self.p = p

    def forward(self, *args):
        if random.random() < self.p:
            return self.transform(*args)
        return args if len(args) > 1 else args[0]


class _GaussianNoise(torch.nn.Module):
    """Add Gaussian noise to image only (not mask)."""
    def __init__(self, std=0.03, p=0.3):
        super().__init__()
        self.std = std
        self.p = p

    def forward(self, image, mask):
        if random.random() < self.p and image.is_floating_point():
            noise = torch.randn_like(image) * self.std
            image = torch.clamp(image + noise, 0, 1)
        return image, mask


class _RandomGamma(torch.nn.Module):
    """Random gamma correction on image only. Works on normalized images."""
    def __init__(self, gamma_range=(0.8, 1.2), p=0.3):
        super().__init__()
        self.gamma_range = gamma_range
        self.p = p

    def forward(self, image, mask):
        if random.random() < self.p and image.is_floating_point():
            gamma = random.uniform(*self.gamma_range)
            # Gamma needs positive values — shift to [0,1], apply, shift back
            imin, imax = image.min(), image.max()
            if imax > imin:
                img_01 = (image - imin) / (imax - imin)
                img_01 = img_01.pow(gamma)
                image = img_01 * (imax - imin) + imin
        return image, mask


def get_training_augmentation(img_size: int = 512, aug_cfg: dict | None = None):
    """
    Heavy augmentation pipeline for training on small retinal datasets.

    Returns a callable that takes (image_tensor, mask_tv_tensor) and returns
    (augmented_image, augmented_mask).

    Includes geometric, color, noise, and dropout transforms.
    """
    aug_cfg = aug_cfg or {}

    # Geometric transforms (applied to both image + mask)
    geometric = v2.Compose([
        v2.RandomHorizontalFlip(p=float(aug_cfg.get('hflip_p', 0.5))),
        v2.RandomVerticalFlip(p=float(aug_cfg.get('vflip_p', 0.5))),
        v2.RandomRotation(degrees=float(aug_cfg.get('rotation_deg', 45)), fill=0),
        v2.RandomAffine(
            degrees=0,
            translate=tuple(aug_cfg.get('translate', [0.1, 0.1])),
            scale=tuple(aug_cfg.get('scale', [0.85, 1.15])),
            fill=0,
        ),
        _RandomApply(
            v2.ElasticTransform(
                alpha=float(aug_cfg.get('elastic_alpha', 50.0)),
                sigma=float(aug_cfg.get('elastic_sigma', 5.0)),
            ),
            p=float(aug_cfg.get('elastic_p', 0.3)),
        ),
        _RandomApply(
            v2.RandomPerspective(
                distortion_scale=float(aug_cfg.get('perspective_distortion', 0.25)),
                fill=0,
            ),
            p=float(aug_cfg.get('perspective_p', 0.15)),
        ),
    ])

    # Color / intensity transforms (image only via v2 — masks unaffected)
    color = v2.Compose([
        v2.ColorJitter(
            brightness=float(aug_cfg.get('brightness', 0.3)),
            contrast=float(aug_cfg.get('contrast', 0.3)),
            saturation=float(aug_cfg.get('saturation', 0.2)),
            hue=float(aug_cfg.get('hue', 0.1)),
        ),
        _RandomApply(
            v2.GaussianBlur(
                kernel_size=int(aug_cfg.get('blur_kernel', 3)),
                sigma=tuple(aug_cfg.get('blur_sigma', [0.1, 2.0])),
            ),
            p=float(aug_cfg.get('blur_p', 0.2)),
        ),
    ])

    # Convert + normalize
    finalize = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Custom noise + gamma (operate on float tensors after conversion)
    noise = v2.Compose([
        _GaussianNoise(
            std=float(aug_cfg.get('noise_std', 0.03)),
            p=float(aug_cfg.get('noise_p', 0.3)),
        ),
        _RandomGamma(
            gamma_range=tuple(aug_cfg.get('gamma_range', [0.8, 1.2])),
            p=float(aug_cfg.get('gamma_p', 0.3)),
        ),
    ])

    # Dropout (RandomErasing on image)
    dropout = _RandomApply(
        v2.RandomErasing(
            p=1.0,
            scale=tuple(aug_cfg.get('erase_scale', [0.02, 0.05])),
            ratio=tuple(aug_cfg.get('erase_ratio', [0.5, 2.0])),
        ),
        p=float(aug_cfg.get('erase_p', 0.3)),
    )

    class TrainAugmentation:
        def __call__(self, image, mask):
            # image: (3, H, W) uint8 tv_tensors.Image
            # mask: (5, H, W) uint8/float tv_tensors.Mask

            # Geometric (joint)
            image, mask = geometric(image, mask)

            # Color (image only — v2 auto-skips masks for photometric transforms)
            image, mask = color(image, mask)

            # Convert to float + normalize
            image, mask = finalize(image, mask)

            # Noise (image only)
            image, mask = noise(image, mask)

            # Dropout (image only)
            image = dropout(image)

            return image, mask

    return TrainAugmentation()


def get_validation_augmentation(img_size: int = 512):
    """Validation: normalize only (resize done in dataset)."""
    finalize = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    class ValAugmentation:
        def __call__(self, image, mask):
            image, mask = finalize(image, mask)
            return image, mask

    return ValAugmentation()


def get_tta_transforms():
    """
    Test-Time Augmentation transforms.
    Returns list of (forward_fn, inverse_fn) pairs.
    """
    def flip_h(t):
        return t.flip(-1)

    def flip_v(t):
        return t.flip(-2)

    def identity(t):
        return t

    return [
        (identity, identity),
        (flip_h, flip_h),
        (flip_v, flip_v),
    ]
