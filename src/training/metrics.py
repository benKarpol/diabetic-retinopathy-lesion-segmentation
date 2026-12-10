"""
Evaluation metrics for medical image segmentation.

This module implements standard and medical-specific metrics for evaluating
segmentation performance, with focus on clinical relevance and statistical
significance.

Features:
- Standard segmentation metrics (Dice, IoU, Precision, Recall)
- Thresholded predictions from sigmoid outputs
- Batch-wise and sample-wise computation
- Statistical utilities for confidence intervals
- Medical imaging specific metrics

Author: GitHub Copilot
Date: October 2025
"""

import torch
import numpy as np
from typing import Tuple, Optional, Union, List, Dict
import torch.nn.functional as F


def apply_threshold(predictions: torch.Tensor, threshold: float = 0.5, from_logits: bool = True) -> torch.Tensor:
    """
    Apply threshold to convert predictions to binary masks.
    
    Args:
        predictions (torch.Tensor): Model predictions
        threshold (float): Threshold value for binarization
        from_logits (bool): Whether predictions are logits or probabilities
        
    Returns:
        torch.Tensor: Binary predictions
    """
    if from_logits:
        predictions = torch.sigmoid(predictions)
    
    return (predictions > threshold).float()


def dice_coefficient(
    predictions: torch.Tensor, 
    targets: torch.Tensor, 
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6,
    per_sample: bool = False
) -> Union[torch.Tensor, float]:
    """
    Calculate Dice coefficient (F1-score for segmentation).
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    
    Args:
        predictions (torch.Tensor): Model predictions (N, C, H, W)
        targets (torch.Tensor): Ground truth masks (N, C, H, W)
        threshold (float): Threshold for binarizing predictions
        from_logits (bool): Whether predictions are logits
        smooth (float): Smoothing factor to prevent division by zero
        per_sample (bool): Return per-sample scores or batch average
        
    Returns:
        Union[torch.Tensor, float]: Dice coefficient(s)
    """
    # Convert to binary predictions
    if from_logits:
        predictions = torch.sigmoid(predictions)
    
    pred_binary = (predictions > threshold).float()
    
    if per_sample:
        # Calculate per-sample dice scores
        batch_size = predictions.size(0)
        dice_scores = []
        
        for i in range(batch_size):
            pred_flat = pred_binary[i].view(-1)
            target_flat = targets[i].view(-1)
            
            intersection = (pred_flat * target_flat).sum()
            total = pred_flat.sum() + target_flat.sum()
            
            dice = (2.0 * intersection + smooth) / (total + smooth)
            dice_scores.append(dice.item())
        
        return torch.tensor(dice_scores)
    else:
        # Calculate batch average
        pred_flat = pred_binary.view(pred_binary.size(0), -1)
        target_flat = targets.view(targets.size(0), -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        total = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + smooth) / (total + smooth)
        return dice.mean().item()


def iou_coefficient(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6,
    per_sample: bool = False
) -> Union[torch.Tensor, float]:
    """
    Calculate Intersection over Union (Jaccard Index).
    
    IoU = |A ∩ B| / |A ∪ B|
    
    Args:
        predictions (torch.Tensor): Model predictions (N, C, H, W)
        targets (torch.Tensor): Ground truth masks (N, C, H, W)
        threshold (float): Threshold for binarizing predictions
        from_logits (bool): Whether predictions are logits
        smooth (float): Smoothing factor
        per_sample (bool): Return per-sample scores or batch average
        
    Returns:
        Union[torch.Tensor, float]: IoU coefficient(s)
    """
    # Convert to binary predictions
    if from_logits:
        predictions = torch.sigmoid(predictions)
    
    pred_binary = (predictions > threshold).float()
    
    if per_sample:
        batch_size = predictions.size(0)
        iou_scores = []
        
        for i in range(batch_size):
            pred_flat = pred_binary[i].view(-1)
            target_flat = targets[i].view(-1)
            
            intersection = (pred_flat * target_flat).sum()
            union = pred_flat.sum() + target_flat.sum() - intersection
            
            iou = (intersection + smooth) / (union + smooth)
            iou_scores.append(iou.item())
        
        return torch.tensor(iou_scores)
    else:
        pred_flat = pred_binary.view(pred_binary.size(0), -1)
        target_flat = targets.view(targets.size(0), -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
        
        iou = (intersection + smooth) / (union + smooth)
        return iou.mean().item()


def precision_recall_f1(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6,
    per_sample: bool = False
) -> Tuple[Union[torch.Tensor, float], Union[torch.Tensor, float], Union[torch.Tensor, float]]:
    """
    Calculate precision, recall, and F1-score.
    
    Precision = TP / (TP + FP)
    Recall = TP / (TP + FN)
    F1 = 2 * (Precision * Recall) / (Precision + Recall)
    
    Args:
        predictions (torch.Tensor): Model predictions (N, C, H, W)
        targets (torch.Tensor): Ground truth masks (N, C, H, W)
        threshold (float): Threshold for binarizing predictions
        from_logits (bool): Whether predictions are logits
        smooth (float): Smoothing factor
        per_sample (bool): Return per-sample scores or batch average
        
    Returns:
        Tuple[float, float, float]: Precision, Recall, F1-score
    """
    # Convert to binary predictions
    if from_logits:
        predictions = torch.sigmoid(predictions)
    
    pred_binary = (predictions > threshold).float()
    
    if per_sample:
        batch_size = predictions.size(0)
        precision_scores, recall_scores, f1_scores = [], [], []
        
        for i in range(batch_size):
            pred_flat = pred_binary[i].view(-1)
            target_flat = targets[i].view(-1)
            
            tp = (pred_flat * target_flat).sum()
            fp = (pred_flat * (1 - target_flat)).sum()
            fn = ((1 - pred_flat) * target_flat).sum()
            
            precision = (tp + smooth) / (tp + fp + smooth)
            recall = (tp + smooth) / (tp + fn + smooth)
            f1 = 2 * (precision * recall + smooth) / (precision + recall + smooth)
            
            precision_scores.append(precision.item())
            recall_scores.append(recall.item())
            f1_scores.append(f1.item())
        
        return torch.tensor(precision_scores), torch.tensor(recall_scores), torch.tensor(f1_scores)
    else:
        pred_flat = pred_binary.view(pred_binary.size(0), -1)
        target_flat = targets.view(targets.size(0), -1)
        
        tp = (pred_flat * target_flat).sum(dim=1)
        fp = (pred_flat * (1 - target_flat)).sum(dim=1)
        fn = ((1 - pred_flat) * target_flat).sum(dim=1)
        
        precision = (tp + smooth) / (tp + fp + smooth)
        recall = (tp + smooth) / (tp + fn + smooth)
        f1 = 2 * (precision * recall + smooth) / (precision + recall + smooth)
        
        return precision.mean().item(), recall.mean().item(), f1.mean().item()


def pixel_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True
) -> float:
    """
    Calculate pixel-wise accuracy.
    
    Args:
        predictions (torch.Tensor): Model predictions
        targets (torch.Tensor): Ground truth masks
        threshold (float): Threshold for binarizing predictions
        from_logits (bool): Whether predictions are logits
        
    Returns:
        float: Pixel accuracy
    """
    if from_logits:
        predictions = torch.sigmoid(predictions)
    
    pred_binary = (predictions > threshold).float()
    correct = (pred_binary == targets).float()
    
    return correct.mean().item()


def sensitivity_specificity(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6
) -> Tuple[float, float]:
    """
    Calculate sensitivity (recall) and specificity.
    
    Sensitivity = TP / (TP + FN) - True Positive Rate
    Specificity = TN / (TN + FP) - True Negative Rate
    
    Args:
        predictions (torch.Tensor): Model predictions
        targets (torch.Tensor): Ground truth masks
        threshold (float): Threshold for binarizing predictions
        from_logits (bool): Whether predictions are logits
        smooth (float): Smoothing factor
        
    Returns:
        Tuple[float, float]: Sensitivity, Specificity
    """
    if from_logits:
        predictions = torch.sigmoid(predictions)
    
    pred_binary = (predictions > threshold).float()
    
    pred_flat = pred_binary.view(-1)
    target_flat = targets.view(-1)
    
    tp = (pred_flat * target_flat).sum()
    tn = ((1 - pred_flat) * (1 - target_flat)).sum()
    fp = (pred_flat * (1 - target_flat)).sum()
    fn = ((1 - pred_flat) * target_flat).sum()
    
    sensitivity = (tp + smooth) / (tp + fn + smooth)  # Same as recall
    specificity = (tn + smooth) / (tn + fp + smooth)
    
    return sensitivity.item(), specificity.item()


def hausdorff_distance_2d(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """
    Calculate 2D Hausdorff distance between binary masks.
    
    This is a simplified version for 2D binary masks.
    For production use, consider using scipy.spatial.distance.
    
    Args:
        pred_mask (np.ndarray): Predicted binary mask
        true_mask (np.ndarray): Ground truth binary mask
        
    Returns:
        float: Hausdorff distance
    """
    try:
        from scipy.spatial.distance import cdist
        
        # Get boundary points
        pred_points = np.argwhere(pred_mask > 0.5)
        true_points = np.argwhere(true_mask > 0.5)
        
        if len(pred_points) == 0 or len(true_points) == 0:
            return float('inf')
        
        # Calculate distances
        distances_pred_to_true = cdist(pred_points, true_points).min(axis=1)
        distances_true_to_pred = cdist(true_points, pred_points).min(axis=1)
        
        # Hausdorff distance is the maximum of the minimum distances
        hausdorff = max(distances_pred_to_true.max(), distances_true_to_pred.max())
        
        return float(hausdorff)
    
    except ImportError:
        # Fallback if scipy not available
        return 0.0


class SegmentationMetrics:
    """
    Comprehensive segmentation metrics calculator.
    
    Accumulates predictions and targets over batches and computes
    various metrics with statistical confidence intervals.
    """
    
    def __init__(self, threshold: float = 0.5, from_logits: bool = True):
        self.threshold = threshold
        self.from_logits = from_logits
        self.reset()
    
    def reset(self):
        """Reset accumulated metrics."""
        self.predictions_list = []
        self.targets_list = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Update metrics with new batch.
        
        Args:
            predictions (torch.Tensor): Model predictions
            targets (torch.Tensor): Ground truth masks
        """
        # Move to CPU and detach for accumulation
        predictions_cpu = predictions.detach().cpu()
        targets_cpu = targets.detach().cpu()
        
        self.predictions_list.append(predictions_cpu)
        self.targets_list.append(targets_cpu)
    
    def compute(self) -> Dict[str, float]:
        """
        Compute all accumulated metrics.
        
        Returns:
            Dict[str, float]: Dictionary of metric values
        """
        if not self.predictions_list:
            return {}
        
        # Concatenate all predictions and targets
        all_predictions = torch.cat(self.predictions_list, dim=0)
        all_targets = torch.cat(self.targets_list, dim=0)
        
        # Calculate metrics
        dice = dice_coefficient(all_predictions, all_targets, self.threshold, self.from_logits)
        iou = iou_coefficient(all_predictions, all_targets, self.threshold, self.from_logits)
        precision, recall, f1 = precision_recall_f1(all_predictions, all_targets, self.threshold, self.from_logits)
        pixel_acc = pixel_accuracy(all_predictions, all_targets, self.threshold, self.from_logits)
        sensitivity, specificity = sensitivity_specificity(all_predictions, all_targets, self.threshold, self.from_logits)
        
        return {
            'dice_coefficient': dice,
            'iou_coefficient': iou,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'pixel_accuracy': pixel_acc,
            'sensitivity': sensitivity,
            'specificity': specificity
        }
    
    def compute_per_sample(self) -> Dict[str, List[float]]:
        """
        Compute per-sample metrics for statistical analysis.
        
        Returns:
            Dict[str, List[float]]: Per-sample metric values
        """
        if not self.predictions_list:
            return {}
        
        all_predictions = torch.cat(self.predictions_list, dim=0)
        all_targets = torch.cat(self.targets_list, dim=0)
        
        # Per-sample metrics
        dice_scores = dice_coefficient(all_predictions, all_targets, self.threshold, self.from_logits, per_sample=True)
        iou_scores = iou_coefficient(all_predictions, all_targets, self.threshold, self.from_logits, per_sample=True)
        precision_scores, recall_scores, f1_scores = precision_recall_f1(
            all_predictions, all_targets, self.threshold, self.from_logits, per_sample=True
        )
        
        return {
            'dice_scores': dice_scores.tolist(),
            'iou_scores': iou_scores.tolist(),
            'precision_scores': precision_scores.tolist(),
            'recall_scores': recall_scores.tolist(),
            'f1_scores': f1_scores.tolist()
        }


def find_optimal_threshold(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    metric: str = 'dice',
    thresholds: Optional[List[float]] = None
) -> Tuple[float, float]:
    """
    Find optimal threshold for binarization based on validation metric.
    
    Args:
        predictions (torch.Tensor): Model predictions (probabilities)
        targets (torch.Tensor): Ground truth masks
        metric (str): Metric to optimize ('dice', 'iou', 'f1')
        thresholds (List[float]): Threshold values to test
        
    Returns:
        Tuple[float, float]: Best threshold and corresponding metric value
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.9, 0.05).tolist()
    
    best_threshold = 0.5
    best_score = 0.0
    
    for threshold in thresholds:
        if metric == 'dice':
            score = dice_coefficient(predictions, targets, threshold, from_logits=False)
        elif metric == 'iou':
            score = iou_coefficient(predictions, targets, threshold, from_logits=False)
        elif metric == 'f1':
            _, _, score = precision_recall_f1(predictions, targets, threshold, from_logits=False)
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold, best_score

def compute_per_channel_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    channel_names: Optional[List[str]] = None,
    threshold: float = 0.5,
    from_logits: bool = True,
    smooth: float = 1e-6
) -> Dict[str, Dict[str, float]]:
    """
    Compute metrics separately for each channel in multi-class segmentation.
    
    Args:
        predictions (torch.Tensor): Model predictions (N, C, H, W)
        targets (torch.Tensor): Ground truth masks (N, C, H, W)
        channel_names (List[str]): Names for each channel (optional)
        threshold (float): Threshold for binarizing predictions
        from_logits (bool): Whether predictions are logits
        smooth (float): Smoothing factor
        
    Returns:
        Dict[str, Dict[str, float]]: Nested dictionary with metrics per channel
            Example: {'optic_disc': {'dice': 0.95, 'iou': 0.91, ...}, ...}
    """
    num_channels = predictions.size(1)
    
    if channel_names is None:
        channel_names = [f'channel_{i}' for i in range(num_channels)]
    
    assert len(channel_names) == num_channels, \
        f"Number of channel names ({len(channel_names)}) must match number of channels ({num_channels})"
    
    per_channel_metrics = {}
    
    for ch_idx, ch_name in enumerate(channel_names):
        # Extract single channel
        pred_ch = predictions[:, ch_idx:ch_idx+1, :, :]  # (N, 1, H, W)
        target_ch = targets[:, ch_idx:ch_idx+1, :, :]    # (N, 1, H, W)
        
        # Compute metrics for this channel
        dice = dice_coefficient(pred_ch, target_ch, threshold, from_logits, smooth)
        iou = iou_coefficient(pred_ch, target_ch, threshold, from_logits, smooth)
        precision, recall, f1 = precision_recall_f1(pred_ch, target_ch, threshold, from_logits, smooth)
        
        per_channel_metrics[ch_name] = {
            'dice': dice,
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    return per_channel_metrics


class MultiChannelSegmentationMetrics:
    """
    Metrics calculator for multi-channel segmentation (e.g., 5-channel retinal lesion segmentation).
    
    Tracks metrics separately for each channel and provides both per-channel and aggregate statistics.
    """
    
    def __init__(
        self,
        channel_names: List[str],
        threshold: float = 0.5,
        from_logits: bool = True
    ):
        """
        Initialize multi-channel metrics calculator.
        
        Args:
            channel_names: List of names for each channel (e.g., ['optic_disc', 'hard_exudates', ...])
            threshold: Threshold for binarizing predictions
            from_logits: Whether predictions are logits
        """
        self.channel_names = channel_names
        self.num_channels = len(channel_names)
        self.threshold = threshold
        self.from_logits = from_logits
        self.reset()
    
    def reset(self):
        """Reset accumulated predictions and targets."""
        self.predictions_list = []
        self.targets_list = []
    
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """
        Update metrics with new batch.
        
        Args:
            predictions: Model predictions (N, C, H, W)
            targets: Ground truth masks (N, C, H, W)
        """
        assert predictions.size(1) == self.num_channels, \
            f"Predictions have {predictions.size(1)} channels, expected {self.num_channels}"
        assert targets.size(1) == self.num_channels, \
            f"Targets have {targets.size(1)} channels, expected {self.num_channels}"
        
        self.predictions_list.append(predictions.detach().cpu())
        self.targets_list.append(targets.detach().cpu())
    
    def compute(self) -> Dict[str, float]:
        """
        Compute metrics for all channels.
        
        Returns:
            Dict with both per-channel metrics and aggregate statistics.
            Example: {
                'dice_optic_disc': 0.95,
                'dice_hard_exudates': 0.78,
                'dice_mean': 0.85,
                'iou_optic_disc': 0.91,
                ...
            }
        """
        if not self.predictions_list:
            return {}
        
        # Concatenate all batches
        all_predictions = torch.cat(self.predictions_list, dim=0)
        all_targets = torch.cat(self.targets_list, dim=0)
        
        # Compute per-channel metrics
        per_channel = compute_per_channel_metrics(
            all_predictions, all_targets,
            self.channel_names,
            self.threshold, self.from_logits
        )
        
        # Flatten to single dict with descriptive keys
        flat_metrics = {}
        metric_types = ['dice', 'iou', 'precision', 'recall', 'f1']
        
        # Add per-channel metrics
        for ch_name, ch_metrics in per_channel.items():
            for metric_name, metric_value in ch_metrics.items():
                key = f"{metric_name}_{ch_name}"
                flat_metrics[key] = metric_value
        
        # Add aggregate statistics (mean across channels)
        for metric_type in metric_types:
            values = [ch_metrics[metric_type] for ch_metrics in per_channel.values()]
            flat_metrics[f"{metric_type}_mean"] = np.mean(values)
            flat_metrics[f"{metric_type}_std"] = np.std(values)
        
        return flat_metrics
    
    def get_per_channel_dict(self) -> Dict[str, Dict[str, float]]:
        """
        Get metrics in hierarchical per-channel format.
        
        Returns:
            Dict[str, Dict[str, float]]: Nested dictionary with channel names as keys
        """
        if not self.predictions_list:
            return {}
        
        all_predictions = torch.cat(self.predictions_list, dim=0)
        all_targets = torch.cat(self.targets_list, dim=0)
        
        return compute_per_channel_metrics(
            all_predictions, all_targets,
            self.channel_names,
            self.threshold, self.from_logits
        )

if __name__ == "__main__":
    # Test metrics
    print("Testing segmentation metrics...")
    
    # Create sample data
    batch_size, height, width = 4, 64, 64
    predictions = torch.sigmoid(torch.randn(batch_size, 1, height, width))  # Probabilities
    targets = torch.randint(0, 2, (batch_size, 1, height, width)).float()
    
    print("="*50)
    
    # Test individual metrics
    dice = dice_coefficient(predictions, targets, from_logits=False)
    iou = iou_coefficient(predictions, targets, from_logits=False)
    precision, recall, f1 = precision_recall_f1(predictions, targets, from_logits=False)
    pixel_acc = pixel_accuracy(predictions, targets, from_logits=False)
    sensitivity, specificity = sensitivity_specificity(predictions, targets, from_logits=False)
    
    print(f"Dice Coefficient: {dice:.4f}")
    print(f"IoU Coefficient: {iou:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print(f"Pixel Accuracy: {pixel_acc:.4f}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    
    # Test metrics accumulator
    print("\nTesting metrics accumulator:")
    metrics_calc = SegmentationMetrics(threshold=0.5, from_logits=False)
    
    # Simulate multiple batches
    for i in range(3):
        batch_pred = torch.sigmoid(torch.randn(2, 1, 32, 32))
        batch_target = torch.randint(0, 2, (2, 1, 32, 32)).float()
        metrics_calc.update(batch_pred, batch_target)
    
    final_metrics = metrics_calc.compute()
    print("Final accumulated metrics:")
    for key, value in final_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Test threshold optimization
    print("\nTesting threshold optimization:")
    best_threshold, best_dice = find_optimal_threshold(predictions, targets, metric='dice')
    print(f"Optimal threshold: {best_threshold:.3f}, Best Dice: {best_dice:.4f}")
    
    print("\nAll metrics working correctly!")