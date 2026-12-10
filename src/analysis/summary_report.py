"""
Quantification Results Summary and Analysis

This script provides a comprehensive overview of the lesion quantification results.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def create_summary_report():
    """Create a comprehensive summary report of quantification results."""
    
    # Load results
    df = pd.read_csv('outputs/quantification/results.csv')
    
    print("="*80)
    print("LESION QUANTIFICATION RESULTS SUMMARY")
    print("="*80)
    
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"   • Total images analyzed: {len(df)}")
    print(f"   • Analysis date: October 24, 2025")
    print(f"   • Dataset: IDRiD Test Set")
    
    print(f"\n🔬 PHYSICAL SCALE ANALYSIS:")
    print(f"   • Mean optic disc diameter: {df['disc_diameter_px'].mean():.1f} ± {df['disc_diameter_px'].std():.1f} pixels")
    print(f"   • Mean scale factor: {df['scale_mm_per_px'].mean():.6f} ± {df['scale_mm_per_px'].std():.6f} mm/pixel")
    print(f"   • Scale range: {df['scale_mm_per_px'].min():.6f} - {df['scale_mm_per_px'].max():.6f} mm/pixel")
    
    print(f"\n💥 HARD EXUDATE QUANTIFICATION:")
    print(f"   • Mean lesion area: {df['exudate_area_mm2'].mean():.3f} ± {df['exudate_area_mm2'].std():.3f} mm²")
    print(f"   • Median lesion area: {df['exudate_area_mm2'].median():.3f} mm²")
    print(f"   • Range: {df['exudate_area_mm2'].min():.3f} - {df['exudate_area_mm2'].max():.3f} mm²")
    print(f"   • Images with lesions: {(df['exudate_area_mm2'] > 0).sum()}/{len(df)} ({(df['exudate_area_mm2'] > 0).mean()*100:.1f}%)")
    
    print(f"\n🎯 SPATIAL RELATIONSHIPS:")
    print(f"   • Mean distance to optic disc: {df['mean_distance_mm'].mean():.2f} ± {df['mean_distance_mm'].std():.2f} mm")
    print(f"   • Minimum distance range: {df['min_distance_mm'].min():.2f} - {df['min_distance_mm'].max():.2f} mm")
    print(f"   • Mean number of lesion regions: {df['num_exudate_regions'].mean():.1f} ± {df['num_exudate_regions'].std():.1f}")
    
    print(f"\n🏆 MOST SIGNIFICANT CASES:")
    print(f"   • Largest lesion area: {df.loc[df['exudate_area_mm2'].idxmax(), 'image_id']} ({df['exudate_area_mm2'].max():.3f} mm²)")
    print(f"   • Most lesion regions: {df.loc[df['num_exudate_regions'].idxmax(), 'image_id']} ({df['num_exudate_regions'].max()} regions)")
    print(f"   • Closest to disc: {df.loc[df['min_distance_mm'].idxmin(), 'image_id']} ({df['min_distance_mm'].min():.2f} mm)")
    
    print(f"\n📈 CLINICAL INSIGHTS:")
    severe_cases = df[df['exudate_area_mm2'] > df['exudate_area_mm2'].quantile(0.75)]
    print(f"   • Severe cases (>75th percentile): {len(severe_cases)} images")
    print(f"   • Severe case threshold: >{df['exudate_area_mm2'].quantile(0.75):.3f} mm²")
    print(f"   • Mean area in severe cases: {severe_cases['exudate_area_mm2'].mean():.3f} mm²")
    
    # Create summary visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Hard Exudate Quantification Analysis Summary', fontsize=16, fontweight='bold')
    
    # 1. Lesion area distribution
    axes[0, 0].hist(df['exudate_area_mm2'], bins=20, alpha=0.7, color='red', edgecolor='black')
    axes[0, 0].set_xlabel('Lesion Area (mm²)')
    axes[0, 0].set_ylabel('Number of Images')
    axes[0, 0].set_title('Distribution of Lesion Areas')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Distance to optic disc
    axes[0, 1].hist(df[df['mean_distance_mm'] > 0]['mean_distance_mm'], bins=15, alpha=0.7, color='blue', edgecolor='black')
    axes[0, 1].set_xlabel('Mean Distance to Optic Disc (mm)')
    axes[0, 1].set_ylabel('Number of Images')
    axes[0, 1].set_title('Distribution of Distances to Optic Disc')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Number of regions vs area
    valid_data = df[df['exudate_area_mm2'] > 0]
    axes[1, 0].scatter(valid_data['num_exudate_regions'], valid_data['exudate_area_mm2'], alpha=0.6, color='green')
    axes[1, 0].set_xlabel('Number of Exudate Regions')
    axes[1, 0].set_ylabel('Total Lesion Area (mm²)')
    axes[1, 0].set_title('Lesion Complexity vs Total Area')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Scale factor distribution
    axes[1, 1].hist(df['scale_mm_per_px'], bins=15, alpha=0.7, color='purple', edgecolor='black')
    axes[1, 1].set_xlabel('Scale Factor (mm/pixel)')
    axes[1, 1].set_ylabel('Number of Images')
    axes[1, 1].set_title('Distribution of Image Scale Factors')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/quantification/summary_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n✅ DELIVERABLES COMPLETED:")
    print(f"   • Quantification module: src/analysis/quantification.py")
    print(f"   • Results CSV: outputs/quantification/results.csv")
    print(f"   • Individual visualizations: outputs/quantification/overlays/ ({len(df)} files)")
    print(f"   • Summary analysis: outputs/quantification/summary_analysis.png")
    
    print(f"\n🎯 TECHNICAL ACHIEVEMENTS:")
    print(f"   • Physical scale calibration using optic disc (1.8mm reference)")
    print(f"   • Automated region detection and quantification")
    print(f"   • Spatial relationship analysis")
    print(f"   • Comprehensive visualization pipeline")
    print(f"   • CSV export for further analysis")
    
    print("="*80)
    
    return df

if __name__ == "__main__":
    create_summary_report()