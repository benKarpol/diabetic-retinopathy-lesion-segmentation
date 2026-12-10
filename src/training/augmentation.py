"""
Data augmentation utilities for medical image segmentation using torchvision.
Provides comprehensive augmentations without requiring additional dependencies.
"""

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import numpy as np
from PIL import Image
import random
from typing import Tuple, Optional


class RandomRotation:
    """Random rotation with angle range."""
    
    def __init__(self, degrees: float, p: float = 0.5):
        self.degrees = degrees
        self.p = p
    
    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            angle = random.uniform(-self.degrees, self.degrees)
            image = TF.rotate(image, angle, interpolation=T.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, angle, interpolation=T.InterpolationMode.NEAREST)
        return image, mask


class RandomHorizontalFlip:
    """Random horizontal flip."""
    
    def __init__(self, p: float = 0.5):
        self.p = p
    
    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            image = TF.hflip(image)
            mask = TF.hflip(mask)
        return image, mask


class ColorJitter:
    """Random color jittering for brightness, contrast, saturation."""
    
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, 
                 saturation: float = 0.2, hue: float = 0.1, p: float = 0.5):
        self.jitter = T.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )
        self.p = p
    
    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            image = self.jitter(image)
        return image, mask


class GaussianNoise:
    """Add Gaussian noise to images."""
    
    def __init__(self, std: float = 0.02, p: float = 0.3):
        self.std = std
        self.p = p
    
    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            noise = torch.randn_like(image) * self.std
            image = torch.clamp(image + noise, 0, 1)
        return image, mask


class GaussianBlur:
    """Apply Gaussian blur."""
    
    def __init__(self, kernel_size: int = 3, sigma: Tuple[float, float] = (0.1, 2.0), p: float = 0.1):
        self.blur = T.GaussianBlur(kernel_size=kernel_size, sigma=sigma)
        self.p = p
    
    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if random.random() < self.p:
            image = self.blur(image)
        return image, mask


class Compose:
    """Compose multiple transforms together."""
    
    def __init__(self, transforms):
        self.transforms = transforms
    
    def __call__(self, image: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask


def get_training_transforms(config):
    """
    Get training augmentations based on config parameters.
    
    Args:
        config: Dictionary containing augmentation parameters
        
    Returns:
        Compose: Training augmentation pipeline
    """
    augmentation_config = config.get('data', {}).get('augmentation', {})
    
    transforms = []
    
    # Geometric augmentations
    if augmentation_config.get('horizontal_flip', 0) > 0:
        transforms.append(
            RandomHorizontalFlip(p=augmentation_config['horizontal_flip'])
        )
    
    if augmentation_config.get('rotation', 0) > 0:
        transforms.append(
            RandomRotation(
                degrees=augmentation_config['rotation'], 
                p=0.5
            )
        )
    
    # Color augmentations
    if augmentation_config.get('brightness_contrast', 0) > 0:
        transforms.append(
            ColorJitter(
                brightness=augmentation_config['brightness_contrast'],
                contrast=augmentation_config['brightness_contrast'],
                saturation=0.1,
                hue=0.05,
                p=0.5
            )
        )
    
    # Noise augmentation
    if augmentation_config.get('gaussian_noise', 0) > 0:
        transforms.append(
            GaussianNoise(
                std=augmentation_config['gaussian_noise'],
                p=0.3
            )
        )
    
    # Blur augmentation
    transforms.append(GaussianBlur(p=0.1))
    
    return Compose(transforms)


def get_validation_transforms(config):
    """
    Get validation transforms (no augmentation).
    
    Args:
        config: Dictionary containing data parameters
        
    Returns:
        Compose: Empty transform pipeline for validation
    """
    # No augmentation for validation
    return Compose([])


class AugmentedDataset:
    """
    Wrapper for dataset with augmentation support using torchvision.
    """
    
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
        self.base_transform = T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        self.mask_transform = T.Compose([
            T.Resize((256, 256), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor()
        ])
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        # Get original data from dataset
        image, mask = self.dataset[idx]
        
        # Convert to PIL if needed
        if isinstance(image, torch.Tensor):
            image = TF.to_pil_image(image)
        if isinstance(mask, torch.Tensor):
            mask = TF.to_pil_image(mask)
        
        # Apply base transforms
        image = self.base_transform(image)
        mask = self.mask_transform(mask)
        
        # Apply augmentations if provided
        if self.transform:
            image, mask = self.transform(image, mask)
        
        return image, mask