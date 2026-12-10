"""
Inference script for diabetic retinopathy lesion segmentation.

This script loads a trained U-Net model checkpoint and performs inference on test images.
Supports batch processing of all images in a directory and saves binary masks.

Features:
- Loads trained model weights from checkpoint
- Processes all images in specified directory
- Configurable input size and grayscale conversion
- Adjustable binary threshold for mask generation
- Saves binary masks as PNG files

Usage:
    python infer.py --weights checkpoints/best_model.pth \
                    --images_dir data/idrid/test/images \
                    --out_dir results/masks \
                    --size 512 \
                    --to_gray \
                    --thr 0.5

Author: GitHub Copilot
Date: October 2025
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple
import warnings

import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
from scipy import ndimage

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models import create_unet


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference on diabetic retinopathy lesion segmentation model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--weights", 
        type=str, 
        required=True,
        help="Path to model checkpoint (.pth file)"
    )
    
    parser.add_argument(
        "--images_dir", 
        type=str, 
        required=True,
        help="Directory containing test images (e.g., data/idrid/test/images)"
    )
    
    parser.add_argument(
        "--out_dir", 
        type=str, 
        required=True,
        help="Output directory for binary masks"
    )
    
    parser.add_argument(
        "--size", 
        type=int, 
        default=512,
        help="Input image size (square resize)"
    )
    
    parser.add_argument(
        "--to_gray", 
        action="store_true",
        help="Convert input images to grayscale"
    )
    
    parser.add_argument(
        "--thr", 
        type=float, 
        default=0.5,
        help="Binary threshold for mask generation (0.0-1.0)"
    )
    
    return parser.parse_args()


def load_model(weights_path: str, device: torch.device) -> torch.nn.Module:
    """
    Load trained U-Net model from checkpoint.
    
    Args:
        weights_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded model in evaluation mode
    """
    print(f"Loading model from: {weights_path}")
    
    # Load checkpoint
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    
    checkpoint = torch.load(weights_path, map_location=device)
    
    # Extract model configuration if available
    if 'config' in checkpoint:
        config = checkpoint['config']
        model_config = config['model']
        model = create_unet(
            in_channels=model_config.get('in_channels', 1),
            out_channels=model_config.get('out_channels', 1),
            features=model_config.get('features', [64, 128, 256, 512])
        )
    else:
        # Default configuration if config not saved
        print("Warning: No config found in checkpoint, using default U-Net configuration")
        model = create_unet(in_channels=1, out_channels=1)
    
    # Load state dict
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    print(f"Model loaded successfully. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model


def get_image_files(images_dir: str) -> List[str]:
    """
    Get list of image files in directory.
    
    Args:
        images_dir: Directory containing images
        
    Returns:
        List of image file paths
    """
    supported_extensions = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}
    image_files = []
    
    for file_path in Path(images_dir).iterdir():
        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
            image_files.append(str(file_path))
    
    return sorted(image_files)


def preprocess_image(
    image_path: str, 
    size: int, 
    to_gray: bool, 
    device: torch.device
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """
    Preprocess image for inference.
    
    Args:
        image_path: Path to input image
        size: Target size for square resize
        to_gray: Convert to grayscale
        device: Device to move tensor to
        
    Returns:
        Preprocessed tensor and original size
    """
    # Load image
    image = Image.open(image_path)
    original_size = image.size  # (width, height)
    
    # Convert to grayscale if requested
    if to_gray:
        if image.mode != 'L':
            image = image.convert('L')
    else:
        # Ensure RGB mode
        if image.mode != 'RGB':
            image = image.convert('RGB')
    
    # Define transforms
    transform_list = [
        transforms.Resize((size, size)),
        transforms.ToTensor(),
    ]
    
    # Add normalization (0-1 range)
    if to_gray:
        transform_list.append(transforms.Normalize(mean=[0.5], std=[0.5]))
    else:
        transform_list.append(transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                                 std=[0.229, 0.224, 0.225]))
    
    transform = transforms.Compose(transform_list)
    
    # Apply transforms and add batch dimension
    tensor = transform(image).unsqueeze(0).to(device)
    
    return tensor, original_size


def postprocess_mask(
    prediction: torch.Tensor, 
    original_size: Tuple[int, int], 
    threshold: float
) -> np.ndarray:
    """
    Postprocess model prediction to binary mask.
    
    Args:
        prediction: Model output tensor [1, 1, H, W]
        original_size: Original image size (width, height)
        threshold: Binary threshold
        
    Returns:
        Binary mask as numpy array
    """
    # Apply sigmoid to convert logits to probabilities
    prob = torch.sigmoid(prediction)
    
    # Resize to original size
    prob_resized = F.interpolate(
        prob, 
        size=original_size[::-1],  # Convert (W, H) to (H, W)
        mode='bilinear', 
        align_corners=False
    )
    
    # Convert to numpy and remove batch/channel dimensions
    prob_np = prob_resized.squeeze().cpu().numpy()
    
    # Apply threshold to create binary mask
    binary_mask = (prob_np > threshold).astype(np.uint8) * 255
    
    return binary_mask


def detect_optic_disc_heuristic(image_array: np.ndarray) -> np.ndarray:
    """
    Detect optic disc using brightness-based heuristic.
    
    Args:
        image_array: RGB image array [H, W, 3]
        
    Returns:
        Binary mask of optic disc [H, W] with values 0 or 255
    """
    # Convert to grayscale
    if len(image_array.shape) == 3:
        gray = np.mean(image_array, axis=2)
    else:
        gray = image_array
    
    # Find brightest region (top 1% brightest pixels)
    threshold = np.percentile(gray, 99)
    bright_mask = (gray > threshold).astype(np.uint8)
    
    # Fill holes
    filled = ndimage.binary_fill_holes(bright_mask)
    
    # Find connected components
    labeled, num_features = ndimage.label(filled)
    
    if num_features == 0:
        # Fallback: create dummy disc at center
        center_y, center_x = gray.shape[0] // 2, gray.shape[1] // 2
        y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
        radius = min(gray.shape) // 10
        optic_disc_mask = ((x - center_x)**2 + (y - center_y)**2 <= radius**2).astype(np.uint8)
    else:
        # Find largest connected component
        sizes = ndimage.sum(filled, labeled, range(1, num_features + 1))
        largest_label = np.argmax(sizes) + 1
        optic_disc_mask = (labeled == largest_label).astype(np.uint8)
    
    # Morphological cleanup
    from scipy.ndimage import binary_opening, binary_closing
    kernel_size = max(3, min(gray.shape) // 100)
    optic_disc_mask = binary_opening(optic_disc_mask, iterations=2)
    optic_disc_mask = binary_closing(optic_disc_mask, iterations=2)
    
    return (optic_disc_mask * 255).astype(np.uint8)


def save_dual_masks(
    lesion_mask: np.ndarray,
    optic_mask: np.ndarray,
    out_dir: str,
    image_name: str
):
    """
    Save both lesion and optic disc masks with proper directory structure.
    
    Args:
        lesion_mask: Binary lesion mask [H, W]
        optic_mask: Binary optic disc mask [H, W]
        out_dir: Base output directory
        image_name: Image name without extension
    """
    # Create subdirectories
    lesion_dir = Path(out_dir) / "hard_exudates"
    optic_dir = Path(out_dir) / "optic_disc"
    lesion_dir.mkdir(parents=True, exist_ok=True)
    optic_dir.mkdir(parents=True, exist_ok=True)
    
    # Save with IDRiD naming convention
    lesion_path = lesion_dir / f"{image_name}_EX.tif"
    optic_path = optic_dir / f"{image_name}_OD.tif"
    
    Image.fromarray(lesion_mask, mode='L').save(lesion_path)
    Image.fromarray(optic_mask, mode='L').save(optic_path)


def save_mask(mask: np.ndarray, output_path: str):
    """
    Save binary mask as PNG image.
    
    Args:
        mask: Binary mask array
        output_path: Output file path
    """
    mask_image = Image.fromarray(mask, mode='L')
    mask_image.save(output_path)


def run_inference(
    model: torch.nn.Module,
    images_dir: str,
    out_dir: str,
    size: int,
    to_gray: bool,
    threshold: float,
    device: torch.device
):
    """
    Run inference on all images in directory.
    
    Automatically detects single-channel vs dual-channel models:
    - Single-channel (out_channels=1): Saves flat structure masks
    - Dual-channel (out_channels=2): Saves hierarchical structure with lesions + optic disc
    
    Args:
        model: Trained model
        images_dir: Input images directory
        out_dir: Output directory for masks
        size: Input image size
        to_gray: Convert to grayscale
        threshold: Binary threshold
        device: Device for computation
    """
    # Create output directory
    os.makedirs(out_dir, exist_ok=True)
    
    # Get image files
    image_files = get_image_files(images_dir)
    
    if not image_files:
        print(f"No image files found in: {images_dir}")
        return
    
    # Detect model type by running inference on first image
    with torch.no_grad():
        test_input, _ = preprocess_image(image_files[0], size, to_gray, device)
        test_output = model(test_input)
        num_channels = test_output.shape[1]
        is_dual_channel = (num_channels == 2)
    
    print(f"Found {len(image_files)} images to process")
    print(f"Output directory: {out_dir}")
    print(f"Settings: size={size}, grayscale={to_gray}, threshold={threshold}")
    print(f"Model type: {'Dual-channel (lesions + optic disc)' if is_dual_channel else 'Single-channel (lesions only)'}")
    
    # Process each image
    with torch.no_grad():
        for image_path in tqdm(image_files, desc="Processing images"):
            try:
                # Get image filename without extension
                image_name = Path(image_path).stem
                
                # Load original image for heuristic optic disc (if needed)
                if not is_dual_channel:
                    original_image = np.array(Image.open(image_path))
                
                # Preprocess image
                input_tensor, original_size = preprocess_image(
                    image_path, size, to_gray, device
                )
                
                # Run inference
                prediction = model(input_tensor)
                
                if is_dual_channel:
                    # Dual-channel model: extract both masks from model output
                    lesion_pred = prediction[:, 0:1, :, :]  # Channel 0
                    optic_pred = prediction[:, 1:2, :, :]   # Channel 1
                    
                    lesion_mask = postprocess_mask(lesion_pred, original_size, threshold)
                    optic_mask = postprocess_mask(optic_pred, original_size, threshold)
                    
                    # Save with hierarchical structure
                    save_dual_masks(lesion_mask, optic_mask, out_dir, image_name)
                else:
                    # Single-channel model: get lesion from model, optic from heuristic
                    lesion_mask = postprocess_mask(prediction, original_size, threshold)
                    optic_mask = detect_optic_disc_heuristic(original_image)
                    
                    # Ensure same size
                    if optic_mask.shape != lesion_mask.shape:
                        optic_mask = np.array(Image.fromarray(optic_mask).resize(
                            (lesion_mask.shape[1], lesion_mask.shape[0]), 
                            Image.Resampling.NEAREST
                        ))
                    
                    # Save with hierarchical structure
                    save_dual_masks(lesion_mask, optic_mask, out_dir, image_name)
                
            except Exception as e:
                print(f"Error processing {image_path}: {str(e)}")
                continue
    
    print(f"Inference completed. Masks saved to: {out_dir}")


def main():
    """Main inference function."""
    args = parse_args()
    
    # Validate arguments
    if args.thr < 0.0 or args.thr > 1.0:
        raise ValueError("Threshold must be between 0.0 and 1.0")
    
    if args.size <= 0:
        raise ValueError("Size must be positive")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    model = load_model(args.weights, device)
    
    # Run inference
    run_inference(
        model=model,
        images_dir=args.images_dir,
        out_dir=args.out_dir,
        size=args.size,
        to_gray=args.to_gray,
        threshold=args.thr,
        device=device
    )


if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore')
    main()