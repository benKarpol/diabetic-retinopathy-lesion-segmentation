"""
Experiment Tracking System for Multi-Class Retinal Lesion Segmentation

This module provides comprehensive experiment tracking functionality:
- Unique experiment IDs with timestamps
- Complete parameter logging (model, training, data configs)
- Metric history (per-epoch and per-channel)
- Training curves and comparison plots
- Best model checkpoints with metadata
- Experiment comparison across multiple runs

Directory structure:
experiments/
    exp_YYYYMMDD_HHMMSS_<name>/
        config.json              # Full training configuration
        metrics_history.csv      # Per-epoch metrics for all channels
        training_curves.png      # Loss and Dice curves
        per_channel_curves.png   # Individual channel performance
        best_model.pt            # Best checkpoint based on validation Dice
        final_model.pt           # Final epoch checkpoint
        summary.txt              # Human-readable summary
        tensorboard/             # TensorBoard logs
        sample_predictions/      # Visualization of predictions during training

Author: GitHub Copilot
Date: January 2026
"""

import os
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch


class ExperimentTracker:
    """
    Comprehensive experiment tracking for training runs.
    
    Features:
    - Automatic experiment ID generation
    - Config saving and versioning
    - Metric history tracking (CSV + plots)
    - Model checkpoint management
    - Multi-run comparison plots
    """
    
    def __init__(
        self,
        base_dir: str = "experiments",
        experiment_name: Optional[str] = None,
        config: Optional[Dict] = None
    ):
        """
        Initialize experiment tracker.
        
        Args:
            base_dir: Base directory for all experiments
            experiment_name: Optional name for this experiment
            config: Configuration dictionary to save
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate unique experiment ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if experiment_name:
            self.exp_id = f"exp_{timestamp}_{experiment_name}"
        else:
            self.exp_id = f"exp_{timestamp}"
        
        self.exp_dir = self.base_dir / self.exp_id
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.checkpoint_dir = self.exp_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        self.tensorboard_dir = self.exp_dir / "tensorboard"
        self.tensorboard_dir.mkdir(exist_ok=True)
        
        self.sample_dir = self.exp_dir / "sample_predictions"
        self.sample_dir.mkdir(exist_ok=True)
        
        # Save configuration
        if config:
            self.save_config(config)
        
        # Initialize metrics storage
        self.metrics_history = []
        
        print(f"📊 Experiment initialized: {self.exp_id}")
        print(f"📁 Directory: {self.exp_dir}")
    
    def save_config(self, config: Dict):
        """Save experiment configuration to JSON."""
        config_path = self.exp_dir / "config.json"
        
        # Add metadata
        full_config = {
            "experiment_id": self.exp_id,
            "timestamp": datetime.now().isoformat(),
            "config": config
        }
        
        with open(config_path, 'w') as f:
            json.dump(full_config, f, indent=4)
        
        print(f"✅ Config saved: {config_path}")
    
    def log_metrics(self, epoch: int, metrics: Dict[str, float], phase: str = 'train'):
        """
        Log metrics for a single epoch.
        
        Args:
            epoch: Current epoch number
            metrics: Dictionary of metric values
            phase: 'train' or 'val'
        """
        # Add metadata
        log_entry = {
            'epoch': epoch,
            'phase': phase,
            'timestamp': datetime.now().isoformat()
        }
        log_entry.update(metrics)
        
        self.metrics_history.append(log_entry)
        
        # Save to CSV immediately (incremental saving)
        df = pd.DataFrame(self.metrics_history)
        csv_path = self.exp_dir / "metrics_history.csv"
        df.to_csv(csv_path, index=False)
    
    def save_checkpoint(
        self,
        model_state: Dict,
        optimizer_state: Dict,
        epoch: int,
        metrics: Dict[str, float],
        is_best: bool = False,
        is_final: bool = False
    ):
        """
        Save model checkpoint with metadata.
        
        Args:
            model_state: Model state dict
            optimizer_state: Optimizer state dict
            epoch: Current epoch
            metrics: Current metrics
            is_best: Whether this is the best model so far
            is_final: Whether this is the final model
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer_state,
            'metrics': metrics,
            'experiment_id': self.exp_id,
            'timestamp': datetime.now().isoformat()
        }

        # Always save a rolling latest checkpoint in checkpoints/.
        latest_named_path = self.checkpoint_dir / f"{self.exp_id}_latest.pt"
        latest_alias_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_named_path)
        torch.save(checkpoint, latest_alias_path)
        
        # Save best model
        if is_best:
            best_named_path = self.checkpoint_dir / f"{self.exp_id}_best_model.pt"
            best_alias_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_named_path)
            torch.save(checkpoint, best_alias_path)

            # Compatibility path for older tooling that expects best_model.pt at experiment root.
            best_legacy_path = self.exp_dir / "best_model.pt"
            torch.save(checkpoint, best_legacy_path)
            print(f"💾 Best model saved (epoch {epoch}): {best_named_path}")
        
        # Save final model
        if is_final:
            final_named_path = self.checkpoint_dir / f"{self.exp_id}_final_model.pt"
            final_alias_path = self.checkpoint_dir / "final.pt"
            torch.save(checkpoint, final_named_path)
            torch.save(checkpoint, final_alias_path)

            # Compatibility path for older tooling that expects final_model.pt at experiment root.
            final_legacy_path = self.exp_dir / "final_model.pt"
            torch.save(checkpoint, final_legacy_path)
            print(f"💾 Final model saved: {final_named_path}")
    
    def plot_training_curves(self, save: bool = True):
        """Generate and save training curves."""
        if not self.metrics_history:
            print("⚠️ No metrics to plot yet")
            return
        
        df = pd.DataFrame(self.metrics_history)
        
        # Separate train and val
        train_df = df[df['phase'] == 'train']
        val_df = df[df['phase'] == 'val']
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Curves - {self.exp_id}', fontsize=16, fontweight='bold')
        
        # Plot 1: Loss
        ax = axes[0, 0]
        if 'loss' in train_df.columns:
            ax.plot(train_df['epoch'], train_df['loss'], label='Train Loss', marker='o')
        if 'loss' in val_df.columns:
            ax.plot(val_df['epoch'], val_df['loss'], label='Val Loss', marker='s')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Training & Validation Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Mean Dice Score
        ax = axes[0, 1]
        if 'dice_mean' in train_df.columns:
            ax.plot(train_df['epoch'], train_df['dice_mean'], label='Train Dice', marker='o')
        if 'dice_mean' in val_df.columns:
            ax.plot(val_df['epoch'], val_df['dice_mean'], label='Val Dice', marker='s')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Dice Coefficient')
        ax.set_title('Mean Dice Score (All Channels)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Mean IoU Score
        ax = axes[1, 0]
        if 'iou_mean' in train_df.columns:
            ax.plot(train_df['epoch'], train_df['iou_mean'], label='Train IoU', marker='o')
        if 'iou_mean' in val_df.columns:
            ax.plot(val_df['epoch'], val_df['iou_mean'], label='Val IoU', marker='s')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('IoU Coefficient')
        ax.set_title('Mean IoU Score (All Channels)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Learning Rate (if available)
        ax = axes[1, 1]
        if 'learning_rate' in train_df.columns:
            ax.plot(train_df['epoch'], train_df['learning_rate'], marker='o', color='green')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Learning Rate')
            ax.set_title('Learning Rate Schedule')
            ax.set_yscale('log')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'Learning Rate\nNot Tracked', 
                   ha='center', va='center', fontsize=14)
            ax.axis('off')
        
        plt.tight_layout()
        
        if save:
            plot_path = self.exp_dir / "training_curves.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📈 Training curves saved: {plot_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_per_channel_curves(self, channel_names: List[str], save: bool = True):
        """Generate per-channel performance curves."""
        if not self.metrics_history:
            print("⚠️ No metrics to plot yet")
            return
        
        df = pd.DataFrame(self.metrics_history)
        val_df = df[df['phase'] == 'val']
        
        if val_df.empty:
            print("⚠️ No validation metrics yet")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'Per-Channel Performance - {self.exp_id}', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        for idx, ch_name in enumerate(channel_names):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            
            # Plot Dice score for this channel
            dice_col = f'dice_{ch_name}'
            iou_col = f'iou_{ch_name}'
            
            if dice_col in val_df.columns:
                ax.plot(val_df['epoch'], val_df[dice_col], 
                       label='Dice', marker='o', color=colors[idx], linewidth=2)
            
            if iou_col in val_df.columns:
                ax.plot(val_df['epoch'], val_df[iou_col], 
                       label='IoU', marker='s', color=colors[idx], 
                       alpha=0.6, linestyle='--', linewidth=2)
            
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Score')
            ax.set_title(f'{ch_name.replace("_", " ").title()}')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim([0, 1])
        
        # Hide unused subplots
        for idx in range(len(channel_names), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save:
            plot_path = self.exp_dir / "per_channel_curves.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📈 Per-channel curves saved: {plot_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_summary(self):
        """Generate human-readable summary report."""
        if not self.metrics_history:
            print("⚠️ No metrics to summarize yet")
            return
        
        df = pd.DataFrame(self.metrics_history)
        val_df = df[df['phase'] == 'val']
        
        if val_df.empty:
            print("⚠️ No validation metrics yet")
            return
        
        summary_path = self.exp_dir / "summary.txt"
        
        with open(summary_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"EXPERIMENT SUMMARY: {self.exp_id}\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total Epochs: {df['epoch'].max()}\n\n")
            
            # Best metrics
            f.write("BEST VALIDATION METRICS:\n")
            f.write("-" * 40 + "\n")
            
            if 'dice_mean' in val_df.columns:
                best_dice_idx = val_df['dice_mean'].idxmax()
                best_dice = val_df.loc[best_dice_idx, 'dice_mean']
                best_dice_epoch = val_df.loc[best_dice_idx, 'epoch']
                f.write(f"Best Mean Dice: {best_dice:.4f} (Epoch {best_dice_epoch})\n")
            
            if 'iou_mean' in val_df.columns:
                best_iou = val_df['iou_mean'].max()
                f.write(f"Best Mean IoU:  {best_iou:.4f}\n")
            
            if 'loss' in val_df.columns:
                best_loss = val_df['loss'].min()
                f.write(f"Best Val Loss:  {best_loss:.4f}\n")
            
            f.write("\n")
            
            # Per-channel best scores
            f.write("BEST PER-CHANNEL DICE SCORES:\n")
            f.write("-" * 40 + "\n")
            
            dice_cols = [col for col in val_df.columns if col.startswith('dice_') and col != 'dice_mean' and col != 'dice_std']
            for col in dice_cols:
                channel_name = col.replace('dice_', '').replace('_', ' ').title()
                best_score = val_df[col].max()
                f.write(f"  {channel_name:20s}: {best_score:.4f}\n")
            
            f.write("\n")
            
            # Final metrics
            f.write("FINAL EPOCH METRICS:\n")
            f.write("-" * 40 + "\n")
            final_row = val_df.iloc[-1]
            
            if 'dice_mean' in final_row:
                f.write(f"Final Mean Dice: {final_row['dice_mean']:.4f}\n")
            if 'iou_mean' in final_row:
                f.write(f"Final Mean IoU:  {final_row['iou_mean']:.4f}\n")
            if 'loss' in final_row:
                f.write(f"Final Val Loss:  {final_row['loss']:.4f}\n")
            
            f.write("\n" + "="*80 + "\n")
        
        print(f"📝 Summary saved: {summary_path}")
    
    def finalize(self):
        """Finalize experiment (call at end of training)."""
        print(f"\n🏁 Finalizing experiment: {self.exp_id}")
        
        # Generate all plots
        self.plot_training_curves(save=True)
        
        # Check if we have channel-specific metrics
        if self.metrics_history:
            df = pd.DataFrame(self.metrics_history)
            dice_cols = [col for col in df.columns if col.startswith('dice_') and col != 'dice_mean' and col != 'dice_std']
            
            if dice_cols:
                channel_names = [col.replace('dice_', '') for col in dice_cols]
                self.plot_per_channel_curves(channel_names, save=True)
        
        # Generate summary
        self.generate_summary()
        
        print(f"✅ Experiment finalized!")
        print(f"📁 All results saved in: {self.exp_dir}")


def compare_experiments(
    experiment_ids: List[str],
    base_dir: str = "experiments",
    metric: str = 'dice_mean',
    phase: str = 'val',
    save_path: Optional[str] = None
):
    """
    Compare multiple experiments on the same plot.
    
    Args:
        experiment_ids: List of experiment IDs to compare
        base_dir: Base directory containing experiments
        metric: Metric to compare (e.g., 'dice_mean', 'loss')
        phase: 'train' or 'val'
        save_path: Optional path to save comparison plot
    """
    base_path = Path(base_dir)
    
    plt.figure(figsize=(12, 6))
    
    for exp_id in experiment_ids:
        exp_dir = base_path / exp_id
        csv_path = exp_dir / "metrics_history.csv"
        
        if not csv_path.exists():
            print(f"⚠️ Metrics not found for {exp_id}")
            continue
        
        df = pd.read_csv(csv_path)
        df_phase = df[df['phase'] == phase]
        
        if metric in df_phase.columns:
            plt.plot(df_phase['epoch'], df_phase[metric], 
                    label=exp_id, marker='o', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel(metric.replace('_', ' ').title(), fontsize=12)
    plt.title(f'Experiment Comparison - {metric.replace("_", " ").title()} ({phase})', 
             fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Comparison plot saved: {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    # Example usage
    print("Testing ExperimentTracker...")
    
    # Create dummy experiment
    config = {
        "model": {"in_channels": 3, "out_channels": 5},
        "training": {"epochs": 100, "lr": 0.0001},
        "data": {"batch_size": 4}
    }
    
    tracker = ExperimentTracker(
        base_dir="experiments",
        experiment_name="test_5channel",
        config=config
    )
    
    # Simulate some epochs
    channel_names = ['optic_disc', 'hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']
    
    for epoch in range(1, 11):
        # Simulate train metrics
        train_metrics = {
            'loss': 0.6 - epoch * 0.02,
            'dice_mean': 0.4 + epoch * 0.03,
            'iou_mean': 0.3 + epoch * 0.02
        }
        for ch in channel_names:
            train_metrics[f'dice_{ch}'] = 0.4 + epoch * 0.03 + np.random.randn() * 0.01
        
        tracker.log_metrics(epoch, train_metrics, phase='train')
        
        # Simulate val metrics
        val_metrics = {
            'loss': 0.65 - epoch * 0.015,
            'dice_mean': 0.35 + epoch * 0.025,
            'iou_mean': 0.25 + epoch * 0.018
        }
        for ch in channel_names:
            val_metrics[f'dice_{ch}'] = 0.35 + epoch * 0.025 + np.random.randn() * 0.02
        
        tracker.log_metrics(epoch, val_metrics, phase='val')
    
    # Finalize
    tracker.finalize()
    
    print("\n✅ Test complete! Check experiments/ directory")
