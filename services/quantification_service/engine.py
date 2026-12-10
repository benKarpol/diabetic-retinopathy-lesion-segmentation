"""Quantification helpers for lesion masks on retinal fundus images."""

import os
import glob
import importlib
from typing import Dict, List, Tuple, Optional
import numpy as np
try:
    pd = importlib.import_module("pandas")
except Exception:
    pd = None
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import ndimage
from scipy.ndimage import label, center_of_mass, binary_erosion, binary_dilation
import warnings

# 8-connectivity (matches the evaluation scripts); min area default is physical (mm^2)
CONNECTIVITY_8 = np.ones((3, 3), dtype=int)
DEFAULT_MIN_SIZE_MM2 = 0.001

warnings.filterwarnings('ignore')


def get_region_properties(binary_mask: np.ndarray) -> List[Dict]:
    """
    Simple implementation of region properties for binary masks.
    
    Args:
        binary_mask (np.ndarray): Binary mask
        
    Returns:
        List[Dict]: List of region properties
    """
    labeled_array, num_features = label(binary_mask, structure=CONNECTIVITY_8)
    regions = []
    
    for i in range(1, num_features + 1):
        region_mask = (labeled_array == i)
        
        # Calculate area
        area = np.sum(region_mask)
        
        # Calculate centroid
        coords = np.where(region_mask)
        if len(coords[0]) > 0:
            centroid = (np.mean(coords[0]), np.mean(coords[1]))
        else:
            centroid = (0, 0)
        
        # Calculate bounding box
        if len(coords[0]) > 0:
            bbox = (np.min(coords[0]), np.min(coords[1]), 
                   np.max(coords[0]), np.max(coords[1]))
        else:
            bbox = (0, 0, 0, 0)
        
        regions.append({
            'area': area,
            'centroid': centroid,
            'bbox': bbox,
            'label': i
        })
    
    return regions


def remove_small_objects(binary_mask: np.ndarray, min_size: int = 10) -> np.ndarray:
    """
    Remove small objects from binary mask.
    
    Args:
        binary_mask (np.ndarray): Binary mask
        min_size (int): Minimum size of objects to keep
        
    Returns:
        np.ndarray: Cleaned binary mask
    """
    labeled_array, num_features = label(binary_mask, structure=CONNECTIVITY_8)
    cleaned = np.zeros_like(binary_mask)
    
    for i in range(1, num_features + 1):
        region_mask = (labeled_array == i)
        if np.sum(region_mask) >= min_size:
            cleaned[region_mask] = 1
    
    return cleaned



def physical_min_size_px(min_size_mm2: float, scale_mm_per_px: float) -> int:
    """Resolution-independent noise filter: convert a physical area (mm^2) to a pixel count via the OD scale."""
    return max(1, int(np.ceil(float(min_size_mm2) / (scale_mm_per_px ** 2))))


def assign_zone_nearest_pixel(region_pixels: np.ndarray, fovea: Tuple[float, float], scale_mm_per_px: float,
                              disc_diameter_px: Optional[float] = None, scheme: str = "etdrs") -> Tuple[str, float]:
    """Zone of a lesion decided by its pixel NEAREST to the fovea (not its centroid).

    region_pixels: (N, 2) array of (row, col). scheme 'etdrs': circles of 1/3/6 mm radius-diameter via mm scale
    (central <=0.5 mm radius, inner <=1.5, outer <=3.0 -> 1/3/6 mm diameters); 'dd': 1/2/3 disc-diameter radius rings.
    Returns (zone_name, min_distance_mm)."""
    d_px = np.sqrt(((region_pixels - np.asarray(fovea, dtype=float)) ** 2).sum(axis=1)).min()
    d_mm = float(d_px * scale_mm_per_px)
    if scheme == "dd":
        if not disc_diameter_px:
            raise ValueError("disc_diameter_px required for 'dd' scheme")
        r = d_px / disc_diameter_px
        return ("DD<=1" if r <= 1 else "DD1-2" if r <= 2 else "DD2-3" if r <= 3 else "DD>3"), d_mm
    return ("central(1mm)" if d_mm <= 0.5 else "inner(3mm)" if d_mm <= 1.5 else "outer(6mm)" if d_mm <= 3.0 else "outside"), d_mm


def find_boundaries(binary_mask: np.ndarray) -> np.ndarray:
    """
    Find boundaries of binary objects.
    
    Args:
        binary_mask (np.ndarray): Binary mask
        
    Returns:
        np.ndarray: Boundary mask
    """
    eroded = binary_erosion(binary_mask)
    boundaries = binary_mask.astype(np.uint8) - eroded.astype(np.uint8)
    return boundaries


def define_quadrants(disc_centroid: Tuple[float, float], image_shape: Tuple[int, int]) -> Dict[str, Dict]:
    """
    Define quadrant boundaries based on optic disc center.
    
    Args:
        disc_centroid: (row, col) coordinates of optic disc center
        image_shape: (height, width) of the image
    
    Returns:
        Dict mapping quadrant names to boundary definitions
    """
    row, col = disc_centroid
    height, width = image_shape[:2]
    
    return {
        'superior': {'row_range': (0, row), 'name': 'Superior'},
        'inferior': {'row_range': (row, height), 'name': 'Inferior'},
        'nasal': {'col_range': (0, col), 'name': 'Nasal'},
        'temporal': {'col_range': (col, width), 'name': 'Temporal'}
    }


def assign_to_quadrant(centroid: Tuple[float, float], disc_centroid: Tuple[float, float]) -> str:
    """
    Assign a lesion to a quadrant based on its centroid relative to optic disc.
    
    Args:
        centroid: (row, col) coordinates of lesion centroid
        disc_centroid: (row, col) coordinates of optic disc center
    
    Returns:
        str: Quadrant name ('Superior-Nasal', 'Superior-Temporal', 'Inferior-Nasal', 'Inferior-Temporal')
    """
    row, col = centroid
    disc_row, disc_col = disc_centroid
    
    vertical = 'Superior' if row < disc_row else 'Inferior'
    horizontal = 'Nasal' if col < disc_col else 'Temporal'
    
    return f"{vertical}-{horizontal}"


def quantify_single_lesion_type(
    lesion_mask: np.ndarray,
    disc_centroid: Tuple[float, float],
    scale_mm_per_px: float,
    lesion_name: str,
    image_shape: Tuple[int, int],
    min_size: int = 5,
    macula_centroid: Optional[Tuple[float, float]] = None,
    min_size_mm2: Optional[float] = DEFAULT_MIN_SIZE_MM2,
    disc_diameter_px: Optional[float] = None
) -> Dict:
    """
    Quantify metrics for a single lesion type.
    
    Args:
        lesion_mask: Binary mask for one lesion type
        disc_centroid: (row, col) coordinates of optic disc center
        scale_mm_per_px: Conversion factor from pixels to mm
        lesion_name: Name of the lesion type
        image_shape: Shape of the image for quadrant definition
        min_size: Minimum lesion size in pixels
    
    Returns:
        Dict with area_mm2, region_count, largest_region_mm2, mean_distance_mm, quadrant_distribution
    """
    # Normalize mask
    if np.max(lesion_mask) > 1:
        lesion_mask = (lesion_mask > 127).astype(np.uint8)
    else:
        lesion_mask = lesion_mask.astype(np.uint8)
    
    # Initialize result
    result = {
        'area_mm2': 0.0,
        'area_px': 0,
        'region_count': 0,
        'largest_region_mm2': 0.0,
        'mean_distance_to_disc_mm': 0.0,
        'min_distance_to_disc_mm': 0.0,
        'mean_distance_to_macula_mm': None,
        'min_distance_to_macula_mm': None,
        'quadrant_distribution': {
            'Superior-Nasal': 0,
            'Superior-Temporal': 0,
            'Inferior-Nasal': 0,
            'Inferior-Temporal': 0
        }
    }
    
    # Calculate total area
    total_area_px = np.sum(lesion_mask)
    result['area_mm2'] = total_area_px * (scale_mm_per_px ** 2)
    result['area_px'] = int(total_area_px)
    
    if total_area_px == 0:
        return result
    
    # Clean small objects and get regions
    if min_size_mm2 is not None:  # physical threshold overrides the hardcoded pixel count
        min_size = physical_min_size_px(min_size_mm2, scale_mm_per_px)
    cleaned_mask = remove_small_objects(lesion_mask, min_size=min_size)
    regions = get_region_properties(cleaned_mask)
    
    result['region_count'] = len(regions)
    
    if len(regions) == 0:
        return result
    
    # Analyze each region
    distances_to_disc_mm = []
    distances_to_macula_mm = []
    areas_mm2 = []
    
    for region in regions:
        # Calculate area
        region_area_mm2 = region['area'] * (scale_mm_per_px ** 2)
        areas_mm2.append(region_area_mm2)
        
        # Calculate distance from optic disc
        centroid = region['centroid']
        distance_px = np.sqrt(
            (centroid[0] - disc_centroid[0])**2 + 
            (centroid[1] - disc_centroid[1])**2
        )
        distance_mm = distance_px * scale_mm_per_px
        distances_to_disc_mm.append(distance_mm)
        
        # If macula provided, compute distance to macula as well
        if macula_centroid is not None:
            macula_distance_px = np.sqrt(
                (centroid[0] - macula_centroid[0])**2 +
                (centroid[1] - macula_centroid[1])**2
            )
            macula_distance_mm = macula_distance_px * scale_mm_per_px
            distances_to_macula_mm.append(macula_distance_mm)

        # Assign to quadrant
        quadrant = assign_to_quadrant(centroid, disc_centroid)
        result['quadrant_distribution'][quadrant] += 1
    
    if macula_centroid is not None:
        lab, n_lab = label(cleaned_mask, structure=CONNECTIVITY_8)
        zones = {'etdrs': {}, 'dd': {}}
        for k in range(1, n_lab + 1):
            pix = np.argwhere(lab == k)
            z, _ = assign_zone_nearest_pixel(pix, macula_centroid, scale_mm_per_px, scheme='etdrs')
            zones['etdrs'][z] = zones['etdrs'].get(z, 0) + 1
            if disc_diameter_px:
                z, _ = assign_zone_nearest_pixel(pix, macula_centroid, scale_mm_per_px, disc_diameter_px, scheme='dd')
                zones['dd'][z] = zones['dd'].get(z, 0) + 1
        result['zone_distribution_nearest_pixel'] = zones

    # Calculate summary statistics
    result['largest_region_mm2'] = max(areas_mm2) if areas_mm2 else 0.0
    result['mean_distance_to_disc_mm'] = np.mean(distances_to_disc_mm) if distances_to_disc_mm else 0.0
    result['min_distance_to_disc_mm'] = min(distances_to_disc_mm) if distances_to_disc_mm else 0.0

    if macula_centroid is not None and distances_to_macula_mm:
        result['mean_distance_to_macula_mm'] = np.mean(distances_to_macula_mm)
        result['min_distance_to_macula_mm'] = min(distances_to_macula_mm)
    
    return result


def quantify_lesions(
    image_id: str,
    optic_disc_mask: np.ndarray,
    hard_exudates_mask: Optional[np.ndarray] = None,
    soft_exudates_mask: Optional[np.ndarray] = None,
    haemorrhages_mask: Optional[np.ndarray] = None,
    microaneurysms_mask: Optional[np.ndarray] = None,
    # Optional macula/fovea mask (if available)
    macula_mask: Optional[np.ndarray] = None,
    # Legacy support for 2-channel mode
    hard_exudate_mask: Optional[np.ndarray] = None,
    min_size_mm2: Optional[float] = DEFAULT_MIN_SIZE_MM2  # None -> legacy pixel minimums
) -> Dict:
    """
    Computes comprehensive lesion quantification metrics for multi-class retinal analysis.
    
    Args:
        image_id: Unique identifier for the image
        optic_disc_mask: Binary mask of optic disc (0/255 or 0/1)
        hard_exudates_mask: Binary mask of hard exudates (optional)
        soft_exudates_mask: Binary mask of soft exudates (optional)
        haemorrhages_mask: Binary mask of haemorrhages (optional)
        microaneurysms_mask: Binary mask of microaneurysms (optional)
        hard_exudate_mask: Legacy parameter for backward compatibility
    
    Returns:
        Dict: Hierarchical dictionary with structure:
            {
                'image_id': str,
                'disc_info': {
                    'diameter_px': float,
                    'diameter_mm': float,
                    'scale_mm_per_px': float,
                    'centroid': tuple
                },
                'lesions': {
                    'hard_exudates': {...metrics...},
                    'soft_exudates': {...metrics...},
                    'haemorrhages': {...metrics...},
                    'microaneurysms': {...metrics...}
                }
            }
    """
    
    # Legacy support: if old parameter is used, map it to new parameter
    if hard_exudate_mask is not None and hard_exudates_mask is None:
        hard_exudates_mask = hard_exudate_mask
    
    # Normalize optic disc mask
    if np.max(optic_disc_mask) > 1:
        optic_disc_mask = (optic_disc_mask > 127).astype(np.uint8)
    else:
        optic_disc_mask = optic_disc_mask.astype(np.uint8)
    
    # Initialize result dictionary with hierarchical structure
    result = {
        'image_id': image_id,
        'disc_info': {
            'diameter_px': 0.0,
            'diameter_mm': 0.0,
            'scale_mm_per_px': 0.0,
            'centroid': (0.0, 0.0),
            'area_mm2': 0.0
        },
        'lesions': {}
    }
    
    # 1. Analyze optic disc to get scale reference
    disc_props = get_region_properties(optic_disc_mask)
    
    if len(disc_props) == 0:
        print(f"Warning: No optic disc found in {image_id}")
        return result
    
    # Get the largest disc region (should be only one)
    disc_region = max(disc_props, key=lambda x: x['area'])
    
    # Calculate equivalent diameter (diameter of circle with same area)
    disc_area_px = disc_region['area']
    disc_diameter_px = 2 * np.sqrt(disc_area_px / np.pi)
    
    # Known optic disc diameter in real world: 1.8 mm
    OPTIC_DISC_DIAMETER_MM = 1.8
    scale_mm_per_px = OPTIC_DISC_DIAMETER_MM / disc_diameter_px
    
    # Get disc centroid
    disc_centroid = disc_region['centroid']  # (row, col) format
    
    # Update disc information
    result['disc_info']['diameter_px'] = disc_diameter_px
    result['disc_info']['diameter_mm'] = OPTIC_DISC_DIAMETER_MM
    result['disc_info']['scale_mm_per_px'] = scale_mm_per_px
    result['disc_info']['centroid'] = disc_centroid
    result['disc_info']['area_mm2'] = disc_area_px * (scale_mm_per_px ** 2)
    # If macula mask is provided, compute its centroid and store
    macula_centroid = None
    if macula_mask is not None:
        if np.max(macula_mask) > 1:
            macula_mask = (macula_mask > 127).astype(np.uint8)
        else:
            macula_mask = macula_mask.astype(np.uint8)

        macula_props = get_region_properties(macula_mask)
        if len(macula_props) > 0:
            macula_region = max(macula_props, key=lambda x: x['area'])
            macula_centroid = macula_region['centroid']
            result['disc_info']['macula_centroid'] = macula_centroid
    
    # Get image shape for quadrant analysis
    image_shape = optic_disc_mask.shape
    
    # 2. Analyze each lesion type
    lesion_types = {
        'hard_exudates': (hard_exudates_mask, 10),
        'soft_exudates': (soft_exudates_mask, 10),
        'haemorrhages': (haemorrhages_mask, 5),
        'microaneurysms': (microaneurysms_mask, 3)  # Smaller minimum size for MA
    }
    
    for lesion_name, (mask, min_size) in lesion_types.items():
        if mask is not None:
            lesion_metrics = quantify_single_lesion_type(
                lesion_mask=mask,
                disc_centroid=disc_centroid,
                scale_mm_per_px=scale_mm_per_px,
                lesion_name=lesion_name,
                image_shape=image_shape,
                min_size=min_size,
                macula_centroid=macula_centroid,
                min_size_mm2=min_size_mm2
            )
            result['lesions'][lesion_name] = lesion_metrics
    
    return result


def create_overlay_visualization(
    image_id: str, 
    original_image: np.ndarray,
    optic_disc_mask: np.ndarray,
    quantification_results: Dict,
    save_path: str,
    hard_exudates_mask: Optional[np.ndarray] = None,
    soft_exudates_mask: Optional[np.ndarray] = None,
    haemorrhages_mask: Optional[np.ndarray] = None,
    microaneurysms_mask: Optional[np.ndarray] = None,
    # Legacy support
    hard_exudate_mask: Optional[np.ndarray] = None
) -> None:
    """
    Creates a multi-color overlay visualization showing all lesion types and optic disc.
    
    Args:
        image_id: Image identifier
        original_image: Original retinal image (RGB)
        optic_disc_mask: Binary mask of optic disc
        quantification_results: Results from quantify_lesions()
        save_path: Path to save the visualization
        hard_exudates_mask: Binary mask of hard exudates (optional)
        soft_exudates_mask: Binary mask of soft exudates (optional)
        haemorrhages_mask: Binary mask of haemorrhages (optional)
        microaneurysms_mask: Binary mask of microaneurysms (optional)
        hard_exudate_mask: Legacy parameter for backward compatibility
    """
    
    # Legacy support
    if hard_exudate_mask is not None and hard_exudates_mask is None:
        hard_exudates_mask = hard_exudate_mask
    
    # Create figure with subplots - 2x3 grid for better multi-lesion display
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle(f'Multi-Lesion Quantification Analysis - {image_id}', fontsize=18, fontweight='bold')
    
    # Normalize optic disc mask
    if np.max(optic_disc_mask) > 1:
        optic_disc_mask = (optic_disc_mask > 127).astype(np.uint8)
    else:
        optic_disc_mask = optic_disc_mask.astype(np.uint8)
    
    # Define color scheme for lesion types
    lesion_colors = {
        'hard_exudates': 'cyan',
        'soft_exudates': 'magenta',
        'haemorrhages': 'red',
        'microaneurysms': 'green',
        'optic_disc': 'yellow',
        'macula': 'white'
    }
    
    # 1. Original image (top-left, spans 2 rows)
    ax1 = fig.add_subplot(gs[0:2, 0])
    ax1.imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None)
    ax1.set_title('Original Fundus Image', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # 2. Multi-color overlay (top-middle, spans 2 rows)
    ax2 = fig.add_subplot(gs[0:2, 1])
    ax2.imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None, alpha=0.7)
    
    # Collect all masks for overlay
    masks_to_plot = [
        (optic_disc_mask, lesion_colors['optic_disc'], 'Optic Disc'),
        (hard_exudates_mask, lesion_colors['hard_exudates'], 'Hard Exudates'),
        (soft_exudates_mask, lesion_colors['soft_exudates'], 'Soft Exudates'),
        (haemorrhages_mask, lesion_colors['haemorrhages'], 'Haemorrhages'),
        (microaneurysms_mask, lesion_colors['microaneurysms'], 'Microaneurysms')
    ]
    
    legend_patches = []
    for mask, color, label in masks_to_plot:
        if mask is not None:
            # Normalize mask
            if np.max(mask) > 1:
                mask = (mask > 127).astype(np.uint8)
            else:
                mask = mask.astype(np.uint8)
            
            if np.sum(mask) > 0:
                ax2.contour(mask, levels=[0.5], colors=color, linewidths=2.5, alpha=0.9)
                legend_patches.append(patches.Patch(color=color, label=label))
    
    ax2.set_title('Multi-Lesion Overlay', fontsize=14, fontweight='bold')
    ax2.axis('off')
    ax2.legend(handles=legend_patches, loc='upper right', fontsize=10)
    
    # 3. Quantification metrics text (top-right, spans 2 rows)
    ax3 = fig.add_subplot(gs[0:2, 2])
    ax3.axis('off')
    
    # Format metrics text
    disc_info = quantification_results.get('disc_info', {})
    lesions_info = quantification_results.get('lesions', {})
    macula_centroid = disc_info.get('macula_centroid', None)
    
    metrics_text = f"""
OPTIC DISC INFORMATION:
• Diameter: {disc_info.get('diameter_px', 0):.1f} px ({disc_info.get('diameter_mm', 0):.2f} mm)
• Scale: {disc_info.get('scale_mm_per_px', 0):.5f} mm/px
• Area: {disc_info.get('area_mm2', 0):.3f} mm²
{('• Macula: detected (plotted)' if macula_centroid is not None else '')}

"""
    
    for lesion_name, lesion_data in lesions_info.items():
        display_name = lesion_name.replace('_', ' ').title()
        metrics_text += f"""{display_name.upper()}:
• Total Area: {lesion_data.get('area_mm2', 0):.4f} mm²
• Region Count: {lesion_data.get('region_count', 0)}
• Largest Region: {lesion_data.get('largest_region_mm2', 0):.4f} mm²
• Mean Distance to Disc: {lesion_data.get('mean_distance_to_disc_mm', 0):.2f} mm
"""

        # Add macula distances if present
        if lesion_data.get('mean_distance_to_macula_mm', None) is not None:
            metrics_text += f"• Mean Distance to Macula: {lesion_data.get('mean_distance_to_macula_mm'):.2f} mm\n"
        metrics_text += "\n"
    
    ax3.text(0.05, 0.95, metrics_text, transform=ax3.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.8", facecolor="lightgray", alpha=0.9))
    
    # 4. Quadrant distribution (bottom-left)
    ax4 = fig.add_subplot(gs[2, 0])
    
    # Aggregate quadrant data across all lesion types
    quadrant_totals = {'Superior-Nasal': 0, 'Superior-Temporal': 0, 
                      'Inferior-Nasal': 0, 'Inferior-Temporal': 0}
    
    for lesion_data in lesions_info.values():
        quad_dist = lesion_data.get('quadrant_distribution', {})
        for quad, count in quad_dist.items():
            quadrant_totals[quad] += count
    
    if sum(quadrant_totals.values()) > 0:
        labels = list(quadrant_totals.keys())
        sizes = list(quadrant_totals.values())
        colors_pie = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        
        ax4.pie(sizes, labels=labels, colors=colors_pie, autopct='%1.1f%%',
               startangle=90, textprops={'fontsize': 9})
        ax4.set_title('Lesion Distribution by Quadrant', fontsize=12, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, 'No lesions detected', ha='center', va='center',
                transform=ax4.transAxes, fontsize=12)
        ax4.set_title('Lesion Distribution by Quadrant', fontsize=12, fontweight='bold')
    
    # 5. Per-lesion type quadrant breakdown (bottom-middle)
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis('off')
    
    quad_text = "QUADRANT BREAKDOWN BY LESION TYPE:\n\n"
    for lesion_name, lesion_data in lesions_info.items():
        display_name = lesion_name.replace('_', ' ').title()
        quad_dist = lesion_data.get('quadrant_distribution', {})
        
        quad_text += f"{display_name}:\n"
        for quad, count in quad_dist.items():
            quad_text += f"  {quad}: {count}\n"
        quad_text += "\n"
    
    ax5.text(0.05, 0.95, quad_text, transform=ax5.transAxes, 
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.8))
    
    # 6. Spatial relationship visualization (bottom-right)
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None, alpha=0.6)
    
    disc_centroid = disc_info.get('centroid', (0, 0))
    
    # Plot disc center
    ax6.plot(disc_centroid[1], disc_centroid[0], 'y*', markersize=15, 
        markeredgecolor='black', markeredgewidth=1, label='Disc Center')

    # If macula is available, plot it
    if macula_centroid is not None:
        ax6.plot(macula_centroid[1], macula_centroid[0], 'wo', markersize=10,
                markeredgecolor='black', markeredgewidth=1, label='Macula')
    
    # Plot lesion centroids with different colors
    for lesion_name, (mask, color, label) in zip(
        ['hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms'],
        [(hard_exudates_mask, lesion_colors['hard_exudates'], 'HE'),
         (soft_exudates_mask, lesion_colors['soft_exudates'], 'SE'),
         (haemorrhages_mask, lesion_colors['haemorrhages'], 'HA'),
         (microaneurysms_mask, lesion_colors['microaneurysms'], 'MA')]
    ):
        if mask is not None:
            # Normalize
            if np.max(mask) > 1:
                mask = (mask > 127).astype(np.uint8)
            else:
                mask = mask.astype(np.uint8)
            
            if np.sum(mask) > 0:
                regions = get_region_properties(mask)
                for region in regions[:20]:  # Limit to first 20 regions to avoid clutter
                    centroid = region['centroid']
                    ax6.plot([disc_centroid[1], centroid[1]], 
                            [disc_centroid[0], centroid[0]], 
                            color=color, linewidth=0.5, alpha=0.4)
                    ax6.plot(centroid[1], centroid[0], 'o', 
                            color=color, markersize=3, alpha=0.7)
    # Add legend for disc and macula
    ax6.legend(loc='lower right', fontsize=9)
    
    ax6.set_title('Spatial Relationships to Optic Disc', fontsize=12, fontweight='bold')
    ax6.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"  Visualization saved: {os.path.basename(save_path)}")


def batch_quantify(data_dir: str, output_csv_path: str):
    """
    Iterates through all images in data/idrid/test/images/ and their masks,
    calls quantify_lesions() for each, and saves results to a CSV file.
    
    Args:
        data_dir (str): Root directory containing the dataset
        output_csv_path (str): Path to save the CSV results
    
    Returns:
        pd.DataFrame: DataFrame containing all quantification results
    """
    
    # Define paths
    images_dir = os.path.join(data_dir, "idrid", "test", "images")
    masks_dir = os.path.join(data_dir, "idrid", "test", "masks")
    hard_exudates_dir = os.path.join(masks_dir, "hard_exudates")
    optic_disc_dir = os.path.join(masks_dir, "optic_disc")
    overlays_dir = os.path.join(os.path.dirname(output_csv_path), "overlays")
    
    # Ensure output directories exist
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    os.makedirs(overlays_dir, exist_ok=True)
    
    # Get all image files
    image_files = glob.glob(os.path.join(images_dir, "*.jpg"))
    
    if pd is None:
        raise RuntimeError("batch_quantify requires pandas, but pandas is not installed in this environment")

    if not image_files:
        print(f"No image files found in {images_dir}")
        return pd.DataFrame()
    
    print(f"Found {len(image_files)} images to process...")
    
    results = []
    processed_count = 0
    
    for image_path in sorted(image_files):
        # Extract image ID
        image_filename = os.path.basename(image_path)
        image_id = os.path.splitext(image_filename)[0]
        
        # Construct mask paths
        hard_exudate_mask_path = os.path.join(hard_exudates_dir, f"{image_id}_EX.tif")
        optic_disc_mask_path = os.path.join(optic_disc_dir, f"{image_id}_OD.tif")
        
        # Check if both masks exist
        if not os.path.exists(hard_exudate_mask_path):
            print(f"Warning: Hard exudate mask not found for {image_id}")
            continue
            
        if not os.path.exists(optic_disc_mask_path):
            print(f"Warning: Optic disc mask not found for {image_id}")
            continue
        
        try:
            # Load images and masks using PIL
            original_image = Image.open(image_path)
            original_image = np.array(original_image)
            
            # Convert to RGB if it's RGBA or ensure it's 3D
            if len(original_image.shape) == 3 and original_image.shape[2] == 4:
                original_image = original_image[:, :, :3]  # Remove alpha channel
            elif len(original_image.shape) == 2:
                original_image = np.stack([original_image] * 3, axis=2)  # Convert grayscale to RGB
            
            hard_exudate_mask = Image.open(hard_exudate_mask_path)
            hard_exudate_mask = np.array(hard_exudate_mask)
            
            optic_disc_mask = Image.open(optic_disc_mask_path)
            optic_disc_mask = np.array(optic_disc_mask)
            
            # Perform quantification
            result = quantify_lesions(
                image_id=image_id,
                optic_disc_mask=optic_disc_mask,
                hard_exudates_mask=hard_exudate_mask,
            )
            results.append(result)
            
            # Create visualization
            overlay_path = os.path.join(overlays_dir, f"{image_id}_quantification.png")
            create_overlay_visualization(
                image_id=image_id,
                original_image=original_image,
                optic_disc_mask=optic_disc_mask,
                quantification_results=result,
                save_path=overlay_path,
                hard_exudates_mask=hard_exudate_mask,
            )
            
            processed_count += 1
            print(f"Processed {processed_count}/{len(image_files)}: {image_id}")
            
        except Exception as e:
            print(f"Error processing {image_id}: {str(e)}")
            continue
    
    # Convert results to DataFrame
    df = pd.DataFrame(results)
    
    if not df.empty:
        # Add summary statistics
        print(f"\nProcessing completed! {len(df)} images analyzed.")
        print(f"Results saved to: {output_csv_path}")
        print(f"Visualizations saved to: {overlays_dir}")
        
        # Save to CSV
        df.to_csv(output_csv_path, index=False)
        
        # Print summary statistics
        print("\n" + "="*60)
        print("QUANTIFICATION SUMMARY STATISTICS")
        print("="*60)
        print(f"Number of images analyzed: {len(df)}")
        print(f"Mean exudate area: {df['exudate_area_mm2'].mean():.3f} ± {df['exudate_area_mm2'].std():.3f} mm²")
        print(f"Mean distance to disc: {df['mean_distance_mm'].mean():.2f} ± {df['mean_distance_mm'].std():.2f} mm")
        print(f"Mean number of exudate regions: {df['num_exudate_regions'].mean():.1f}")
        print(f"Range of exudate areas: {df['exudate_area_mm2'].min():.3f} - {df['exudate_area_mm2'].max():.3f} mm²")
        print("="*60)
        
    else:
        print("No images were successfully processed.")
    
    return df


def main():
    """
    Main function to run the quantification analysis.
    """
    print("="*60)
    print("LESION QUANTIFICATION ANALYSIS")
    print("="*60)
    
    # Define paths
    data_dir = "data"
    output_csv_path = "outputs/quantification/results.csv"
    
    # Run batch quantification
    results_df = batch_quantify(data_dir, output_csv_path)
    
    if not results_df.empty:
        print(f"\nAnalysis complete! Check outputs/quantification/ for results.")
    else:
        print("Analysis failed - no results generated.")


if __name__ == "__main__":
    main()