"""
Quantification utilities for lesion analysis in medical images.
Provides functions to measure area, compute centroids, and calculate distances.
"""

import numpy as np
from typing import Tuple, Union


def compute_area_px(mask: np.ndarray) -> int:
    """
    Compute the area of lesions in pixels.
    
    Args:
        mask: Binary mask where lesions are marked as 1 (or True)
        
    Returns:
        int: Number of pixels containing lesions
    """
    return np.sum(mask > 0)


def px_to_mm2(px: int, pixel_spacing_mm: float) -> float:
    """
    Convert pixel area to square millimeters.
    
    Args:
        px: Area in pixels
        pixel_spacing_mm: Size of one pixel in millimeters
        
    Returns:
        float: Area in square millimeters
    """
    return px * (pixel_spacing_mm ** 2)


def centroid(mask: np.ndarray) -> Tuple[float, float]:
    """
    Compute the centroid (center of mass) of lesions in the mask.
    
    Args:
        mask: Binary mask where lesions are marked as 1 (or True)
        
    Returns:
        Tuple[float, float]: Centroid coordinates as (y, x) in pixels
    """
    # Find all lesion pixels
    lesion_pixels = np.where(mask > 0)
    
    if len(lesion_pixels[0]) == 0:
        # No lesions found, return center of image
        h, w = mask.shape
        return (h / 2.0, w / 2.0)
    
    # Compute center of mass
    y_coords = lesion_pixels[0]
    x_coords = lesion_pixels[1]
    
    centroid_y = np.mean(y_coords)
    centroid_x = np.mean(x_coords)
    
    return (centroid_y, centroid_x)


def distance_from_fovea(centroid_coords: Tuple[float, float], 
                       fovea_xy: Tuple[float, float],
                       pixel_spacing_mm: Union[float, None] = None) -> float:
    """
    Compute distance from lesion centroid to fovea center.
    
    Args:
        centroid_coords: Lesion centroid as (y, x) coordinates
        fovea_xy: Fovea center as (x, y) coordinates  
        pixel_spacing_mm: Optional pixel spacing in mm. If None, returns distance in pixels
        
    Returns:
        float: Distance in millimeters (if pixel_spacing_mm provided) or pixels
    """
    # Extract coordinates
    centroid_y, centroid_x = centroid_coords
    fovea_x, fovea_y = fovea_xy
    
    # Compute Euclidean distance
    dx = centroid_x - fovea_x
    dy = centroid_y - fovea_y
    distance_px = np.sqrt(dx**2 + dy**2)
    
    if pixel_spacing_mm is not None:
        return distance_px * pixel_spacing_mm
    else:
        return distance_px