"""
CLAHE (Contrast-Limited Adaptive Histogram Equalization) Preprocessing

This module implements the preprocessing pipeline from the paper:
"Advanced Segmentation of Diabetic Retinopathy Lesions Using DeepLabv3+"

Key preprocessing steps:
1. Adaptive cropping to remove background noise corners
2. CLAHE enhancement on LAB L-channel for contrast improvement
3. Standardization to target size (512x512)

The paper's preprocessing is critical for achieving 99% accuracy.
It addresses issues like background color noise that can confuse the model.

Reference: Figure 6 & 7 of the paper
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional
import matplotlib.pyplot as plt


class CLAHEPreprocessor:
    """
    Implements CLAHE preprocessing for retinal fundus images.
    
    This follows the paper's preprocessing pipeline which separately addresses:
    - Background cropping to preserve iris region
    - CLAHE on LAB L-channel for enhanced contrast
    """
    
    def __init__(
        self,
        target_size: int = 512,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: int = 8,
        crop_threshold: int = 10,
    ):
        """
        Initialize CLAHE preprocessor.
        
        Args:
            target_size: Target output size (512 standard)
            clahe_clip_limit: CLAHE clip limit (default 2.0)
            clahe_tile_size: CLAHE tile size (default 8)
            crop_threshold: Pixel intensity threshold for background detection
        """
        self.target_size = target_size
        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip_limit,
            tileGridSize=(clahe_tile_size, clahe_tile_size)
        )
        self.crop_threshold = crop_threshold

    def get_crop_bbox(self, image: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Compute a content-preserving crop bbox from the provided image.

        Returns:
            (y_min, y_max, x_min, x_max)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        h, w = gray.shape
        row_sums = np.sum(gray > self.crop_threshold, axis=1)
        col_sums = np.sum(gray > self.crop_threshold, axis=0)

        valid_rows = np.where(row_sums > w * 0.1)[0]
        valid_cols = np.where(col_sums > h * 0.1)[0]

        if len(valid_rows) == 0 or len(valid_cols) == 0:
            return 0, h, 0, w

        y_min, y_max = int(valid_rows[0]), int(valid_rows[-1])
        x_min, x_max = int(valid_cols[0]), int(valid_cols[-1])

        padding = int(0.05 * min(h, w))
        y_min = max(0, y_min - padding)
        y_max = min(h, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(w, x_max + padding)

        return y_min, y_max, x_min, x_max

    @staticmethod
    def crop_with_bbox(image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """Apply a precomputed crop bbox to an image or mask."""
        y_min, y_max, x_min, x_max = bbox
        return image[y_min:y_max, x_min:x_max]
    
    def crop_image(self, image: np.ndarray) -> np.ndarray:
        """
        Adaptively crop image to remove background corners while preserving iris.
        
        Strategy (from paper):
        - Detect rows/columns with mostly black pixels (background)
        - Find valid region bounding box
        - Apply slight padding to preserve iris structure
        
        Args:
            image: Input image (H, W, 3) or (H, W)
            
        Returns:
            Cropped image preserving circular fundus region
        """
        bbox = self.get_crop_bbox(image)
        return self.crop_with_bbox(image, bbox)
    
    def apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE on LAB L-channel (luminosity).
        
        Strategy (from paper):
        1. Convert RGB → LAB color space
        2. Apply CLAHE only to L (lightness) channel
        3. Convert back to RGB
        
        This enhances local contrast while preserving color information.
        
        Args:
            image: RGB image (H, W, 3), value range [0, 255]
            
        Returns:
            CLAHE-enhanced RGB image
        """
        # Convert RGB to LAB
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # Split LAB channels
        l_channel, a_channel, b_channel = cv2.split(lab)
        
        # Apply CLAHE to L channel only
        l_clahe = self.clahe.apply(l_channel)
        
        # Merge back
        lab_clahe = cv2.merge([l_clahe, a_channel, b_channel])
        
        # Convert back to RGB
        rgb_clahe = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        
        return rgb_clahe
    
    def resize_to_target(self, image: np.ndarray) -> np.ndarray:
        """
        Resize image to target size maintaining aspect ratio if possible.
        
        Strategy:
        - If square: resize directly
        - If rectangular: center-crop to square, then resize
        
        Args:
            image: Image to resize
            
        Returns:
            Resized image (target_size, target_size, 3) or (target_size, target_size)
        """
        h, w = image.shape[:2]
        
        # Make square by center-cropping
        if h != w:
            min_dim = min(h, w)
            start_h = (h - min_dim) // 2
            start_w = (w - min_dim) // 2
            image = image[start_h:start_h + min_dim, start_w:start_w + min_dim]
        
        # Resize to target
        if len(image.shape) == 3:
            resized = cv2.resize(image, (self.target_size, self.target_size), 
                                interpolation=cv2.INTER_CUBIC)
        else:
            resized = cv2.resize(image, (self.target_size, self.target_size),
                                interpolation=cv2.INTER_NEAREST)
        
        return resized
    
    def process(
        self,
        image: np.ndarray,
        apply_crop: bool = True,
        apply_clahe: bool = True,
        normalize: bool = True
    ) -> np.ndarray:
        """
        Complete preprocessing pipeline.
        
        Args:
            image: Input RGB image (H, W, 3), value range [0, 255]
            apply_crop: Whether to apply adaptive cropping
            apply_clahe: Whether to apply CLAHE enhancement
            normalize: Whether to normalize to [0, 1]
            
        Returns:
            Preprocessed image (target_size, target_size, 3), normalized to [0, 1] if requested
        """
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 255)).astype(np.uint8)
        
        # Step 1: Adaptive cropping
        if apply_crop:
            image = self.crop_image(image)
        
        # Step 2: Resize to target (makes square)
        image = self.resize_to_target(image)
        
        # Step 3: CLAHE enhancement
        if apply_clahe:
            image = self.apply_clahe(image)
        
        # Step 4: Normalize
        if normalize:
            image = image.astype(np.float32) / 255.0
        
        return image
    
    def process_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Process mask (binary) with same geometric transformations, preserve binary values.
        
        Args:
            mask: Binary mask (H, W), values in {0, 255} or {0, 1}
            
        Returns:
            Processed mask (target_size, target_size), binary {0, 1}
        """
        # Ensure uint8 for cropping
        if mask.dtype != np.uint8:
            mask = (mask > 0).astype(np.uint8) * 255
        
        # Step 1: Adaptive cropping
        mask = self.crop_image(mask)
        
        # Step 2: Resize to target (use nearest neighbor for masks)
        h, w = mask.shape[:2]
        if h != w:
            min_dim = min(h, w)
            start_h = (h - min_dim) // 2
            start_w = (w - min_dim) // 2
            mask = mask[start_h:start_h + min_dim, start_w:start_w + min_dim]
        
        mask = cv2.resize(mask, (self.target_size, self.target_size),
                         interpolation=cv2.INTER_NEAREST)
        
        # Convert to binary {0, 1}
        mask = (mask > 127).astype(np.uint8)
        
        return mask
    
    @staticmethod
    def visualize_preprocessing(
        original: np.ndarray,
        cropped: np.ndarray,
        clahe_applied: np.ndarray,
        final: np.ndarray,
        title: str = "Preprocessing Pipeline"
    ):
        """
        Visualize preprocessing steps.
        
        Args:
            original: Original image
            cropped: After cropping
            clahe_applied: After CLAHE
            final: Final preprocessed image
            title: Title for figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        axes[0, 0].imshow(original)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(cropped)
        axes[0, 1].set_title("After Adaptive Cropping")
        axes[0, 1].axis('off')
        
        axes[1, 0].imshow(clahe_applied)
        axes[1, 0].set_title("After CLAHE on L-channel")
        axes[1, 0].axis('off')
        
        # Final might be normalized [0, 1]
        if final.max() <= 1:
            axes[1, 1].imshow(final, cmap='gray' if len(final.shape) == 2 else None)
        else:
            axes[1, 1].imshow(final)
        axes[1, 1].set_title("Final (512x512, Normalized)")
        axes[1, 1].axis('off')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
