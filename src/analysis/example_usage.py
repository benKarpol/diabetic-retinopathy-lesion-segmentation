"""
Example Usage of the Quantification Module

This script demonstrates how to use the lesion quantification functionality
for individual images or batch processing.
"""

import sys
import os
sys.path.append('src')

from analysis.quantification import quantify_lesions, create_overlay_visualization
from PIL import Image
import numpy as np

def example_single_image_analysis():
    """
    Example of analyzing a single image with the quantification module.
    """
    print("="*60)
    print("SINGLE IMAGE QUANTIFICATION EXAMPLE")
    print("="*60)
    
    # Example with IDRiD_55
    image_id = "IDRiD_55"
    
    # Load the image and masks
    image_path = f"data/idrid/test/images/{image_id}.jpg"
    hard_exudate_path = f"data/idrid/test/maskes/hard_exudates/{image_id}_EX.tif"
    optic_disc_path = f"data/idrid/test/maskes/optic_disc/{image_id}_OD.tif"
    
    # Load using PIL
    original_image = np.array(Image.open(image_path))
    hard_exudate_mask = np.array(Image.open(hard_exudate_path))
    optic_disc_mask = np.array(Image.open(optic_disc_path))
    
    # Perform quantification
    results = quantify_lesions(image_id, hard_exudate_mask, optic_disc_mask)
    
    # Print results
    print(f"Image ID: {results['image_id']}")
    print(f"Optic disc diameter: {results['disc_diameter_px']:.1f} pixels")
    print(f"Scale factor: {results['scale_mm_per_px']:.6f} mm/pixel")
    print(f"Total exudate area: {results['exudate_area_mm2']:.3f} mm²")
    print(f"Number of exudate regions: {results['num_exudate_regions']}")
    print(f"Mean distance to disc: {results['mean_distance_mm']:.2f} mm")
    print(f"Minimum distance to disc: {results['min_distance_mm']:.2f} mm")
    print(f"Largest region area: {results['largest_exudate_area_mm2']:.3f} mm²")
    
    # Create visualization
    output_path = f"outputs/quantification/example_{image_id}_analysis.png"
    create_overlay_visualization(
        image_id, original_image, hard_exudate_mask, 
        optic_disc_mask, results, output_path
    )
    print(f"Visualization saved to: {output_path}")
    
    return results

def clinical_interpretation_example():
    """
    Example of clinical interpretation of quantification results.
    """
    print("\n" + "="*60)
    print("CLINICAL INTERPRETATION EXAMPLE")
    print("="*60)
    
    # Example results from our analysis
    example_results = {
        'image_id': 'IDRiD_55',
        'disc_diameter_px': 484.5,
        'scale_mm_per_px': 0.003715,
        'exudate_area_px': 497671,
        'exudate_area_mm2': 6.868,
        'mean_distance_mm': 6.07,
        'min_distance_mm': 2.01,
        'num_exudate_regions': 391,
        'largest_exudate_area_mm2': 0.782
    }
    
    print("Clinical Assessment Guidelines:")
    print("-" * 30)
    
    # Area assessment
    total_area = example_results['exudate_area_mm2']
    if total_area > 5.0:
        severity = "SEVERE"
    elif total_area > 1.0:
        severity = "MODERATE"
    elif total_area > 0.1:
        severity = "MILD"
    else:
        severity = "MINIMAL"
    
    print(f"Lesion Burden Assessment:")
    print(f"  • Total area: {total_area:.3f} mm² → {severity}")
    
    # Distance assessment
    min_distance = example_results['min_distance_mm']
    if min_distance < 1.5:
        distance_risk = "HIGH (close to optic disc)"
    elif min_distance < 3.0:
        distance_risk = "MODERATE"
    else:
        distance_risk = "LOW"
    
    print(f"Spatial Risk Assessment:")
    print(f"  • Minimum distance to disc: {min_distance:.2f} mm → {distance_risk}")
    
    # Complexity assessment
    num_regions = example_results['num_exudate_regions']
    if num_regions > 200:
        complexity = "VERY HIGH (many scattered lesions)"
    elif num_regions > 100:
        complexity = "HIGH"
    elif num_regions > 50:
        complexity = "MODERATE"
    else:
        complexity = "LOW"
    
    print(f"Lesion Complexity:")
    print(f"  • Number of regions: {num_regions} → {complexity}")
    
    # Overall assessment
    print(f"\nOverall Clinical Impression:")
    print(f"  • Patient {example_results['image_id']} shows {severity.lower()} hard exudate burden")
    print(f"  • {distance_risk.lower()} risk due to proximity to optic disc")
    print(f"  • {complexity.lower()} lesion complexity pattern")
    
    if severity in ["SEVERE", "MODERATE"] or distance_risk == "HIGH":
        print(f"  • RECOMMENDATION: Close monitoring and treatment consideration")
    else:
        print(f"  • RECOMMENDATION: Regular follow-up monitoring")

def main():
    """
    Main function demonstrating quantification module usage.
    """
    print("LESION QUANTIFICATION MODULE - USAGE EXAMPLES")
    print("=" * 80)
    
    # Single image analysis
    results = example_single_image_analysis()
    
    # Clinical interpretation
    clinical_interpretation_example()
    
    print("\n" + "="*60)
    print("MODULE USAGE NOTES")
    print("="*60)
    print("""
Key Functions Available:

1. quantify_lesions(image_id, hard_exudate_mask, optic_disc_mask)
   - Core function for single image analysis
   - Returns dictionary with all quantification metrics
   
2. create_overlay_visualization(image_id, original_image, masks, results, save_path)
   - Creates comprehensive 4-panel visualization
   - Shows original image, overlays, metrics, and spatial relationships
   
3. batch_quantify(data_dir, output_csv_path)
   - Processes entire dataset automatically
   - Saves results to CSV and creates all visualizations

Physical Measurements:
   - Uses optic disc as anatomical reference (1.8mm diameter)
   - Automatically calculates mm/pixel scale for each image
   - All measurements in real-world units (mm, mm²)

Clinical Applications:
   - Lesion burden quantification
   - Spatial relationship analysis
   - Disease progression monitoring
   - Treatment response assessment
    """)

if __name__ == "__main__":
    main()