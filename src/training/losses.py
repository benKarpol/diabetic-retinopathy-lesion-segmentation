"""
Loss functions for medical image segmentation.

This module implements various loss functions commonly used in medical image
segmentation tasks, with focus on handling class imbalance and improving
boundary detection quality.

Features:
- Dice Loss for overlap optimization
- Combined BCE + Dice Loss with configurable weights
- Smooth approximations for differentiable training
- Support for both binary and multi-class segmentation

Author: GitHub Copilot
Date: October 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Union


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks.
    
    Dice loss is particularly effective for segmentation problems with class imbalance,
    as it focuses on the overlap between predicted and ground truth masks.
    
    Formula: 1 - (2 * |A ∩ B| + smooth) / (|A| + |B| + smooth)
    
    Args:
        smooth (float): Smoothing factor to prevent division by zero
        from_logits (bool): Whether input contains raw logits or probabilities
        reduction (str): Reduction method ('mean', 'sum', 'none')
    """
    
    def __init__(self, smooth: float = 1e-6, from_logits: bool = True, reduction: str = 'mean'):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.from_logits = from_logits
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate Dice loss.
        
        Args:
            inputs (torch.Tensor): Model predictions (N, C, H, W) or (N, H, W)
            targets (torch.Tensor): Ground truth masks (N, C, H, W) or (N, H, W)
            
        Returns:
            torch.Tensor: Dice loss value
        """
        # Convert logits to probabilities if needed
        if self.from_logits:
            inputs = torch.sigmoid(inputs)
        
        # Flatten tensors for computation
        inputs_flat = inputs.view(inputs.size(0), -1)  # (N, H*W) or (N, C*H*W)
        targets_flat = targets.view(targets.size(0), -1)
        
        # Calculate intersection and union
        intersection = (inputs_flat * targets_flat).sum(dim=1)
        total = inputs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        
        # Dice coefficient
        dice_coeff = (2.0 * intersection + self.smooth) / (total + self.smooth)
        
        # Dice loss = 1 - dice_coefficient
        dice_loss = 1.0 - dice_coeff
        
        # Apply reduction
        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focal loss down-weights easy examples and focuses learning on hard examples.
    Particularly useful for segmentation with severe class imbalance.
    
    Args:
        alpha (float): Weighting factor for rare class
        gamma (float): Focusing parameter (higher = more focus on hard examples)
        from_logits (bool): Whether input contains raw logits
        reduction (str): Reduction method
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, from_logits: bool = True, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.from_logits = from_logits
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate Focal loss."""
        if self.from_logits:
            bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            p_t = torch.sigmoid(inputs)
        else:
            bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
            p_t = inputs
        
        # Calculate p_t for focal weight
        p_t = torch.where(targets == 1, p_t, 1 - p_t)
        
        # Focal weight
        focal_weight = self.alpha * (1 - p_t) ** self.gamma
        
        # Focal loss
        focal_loss = focal_weight * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class CombinedLoss(nn.Module):
    """
    Combined loss function for segmentation.
    
    Combines Binary Cross-Entropy (BCE) and Dice Loss with configurable weights.
    BCE helps with pixel-wise classification while Dice focuses on overlap quality.
    
    Args:
        bce_weight (float): Weight for BCE component
        dice_weight (float): Weight for Dice component
        smooth (float): Smoothing factor for Dice loss
        focal_gamma (float): If > 0, use Focal loss instead of BCE
        reduction (str): Reduction method
    """
    
    def __init__(
        self, 
        bce_weight: float = 0.5, 
        dice_weight: float = 0.5,
        smooth: float = 1e-6,
        focal_gamma: float = 0.0,
        focal_alpha: float = 1.0,
        reduction: str = 'mean',
        channel_weights: Optional[Union[List[float], torch.Tensor]] = None
    ):
        super(CombinedLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.reduction = reduction
        
        # Per-channel weights for multi-class segmentation
        # Useful for emphasizing smaller/harder classes (e.g., microaneurysms)
        if channel_weights is not None:
            if isinstance(channel_weights, list):
                self.channel_weights = torch.tensor(channel_weights, dtype=torch.float32)
            else:
                self.channel_weights = channel_weights
        else:
            self.channel_weights = None
        
        # Choose BCE or Focal loss
        if focal_gamma > 0:
            self.bce_loss = FocalLoss(
                alpha=focal_alpha,
                gamma=focal_gamma,
                from_logits=True,
                reduction=reduction
            )
        else:
            self.bce_loss = nn.BCEWithLogitsLoss(reduction=reduction)
        
        self.dice_loss = DiceLoss(smooth=smooth, from_logits=True, reduction=reduction)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculate combined loss.
        
        Supports both single-channel and multi-channel predictions.
        For multi-channel (e.g., 5 channels for optic disc + 4 lesion types),
        calculates loss for each channel and combines them with optional per-channel weights.
        
        Args:
            inputs (torch.Tensor): Model logits (N, C, H, W)
            targets (torch.Tensor): Ground truth masks (N, C, H, W)
            
        Returns:
            torch.Tensor: Combined loss value
        """
        # Check if multi-channel (C > 1)
        if inputs.shape[1] > 1:
            num_channels = inputs.shape[1]
            
            # Get channel weights (default to uniform if not provided)
            if self.channel_weights is not None:
                weights = self.channel_weights.to(inputs.device)
                # Ensure correct number of weights
                if len(weights) != num_channels:
                    raise ValueError(f"Number of channel weights ({len(weights)}) must match "
                                   f"number of channels ({num_channels})")
            else:
                weights = torch.ones(num_channels, device=inputs.device)
            
            # Calculate loss for each channel separately
            total_loss = 0.0
            for c in range(num_channels):
                channel_input = inputs[:, c:c+1, :, :]  # Keep channel dim
                channel_target = targets[:, c:c+1, :, :]
                
                bce = self.bce_loss(channel_input, channel_target)
                dice = self.dice_loss(channel_input, channel_target)
                channel_loss = self.bce_weight * bce + self.dice_weight * dice
                
                # Apply channel-specific weight
                total_loss += channel_loss * weights[c]
            
            # Normalize by sum of weights
            combined = total_loss / weights.sum()
        else:
            # Single channel - original behavior
            bce = self.bce_loss(inputs, targets)
            dice = self.dice_loss(inputs, targets)
            combined = self.bce_weight * bce + self.dice_weight * dice
        
        return combined
    
    def get_loss_components(self, inputs: torch.Tensor, targets: torch.Tensor) -> dict:
        """
        Get individual loss components for logging.
        
        Returns:
            dict: Dictionary containing individual loss values
        """
        with torch.no_grad():
            if inputs.shape[1] > 1:
                # Multi-channel: average losses across channels
                total_bce, total_dice = 0.0, 0.0
                for c in range(inputs.shape[1]):
                    channel_input = inputs[:, c:c+1, :, :]
                    channel_target = targets[:, c:c+1, :, :]
                    total_bce += self.bce_loss(channel_input, channel_target)
                    total_dice += self.dice_loss(channel_input, channel_target)
                bce = total_bce / inputs.shape[1]
                dice = total_dice / inputs.shape[1]
            else:
                # Single channel
                bce = self.bce_loss(inputs, targets)
                dice = self.dice_loss(inputs, targets)
            
            combined = self.bce_weight * bce + self.dice_weight * dice
        
        return {
            'bce_loss': bce.item(),
            'dice_loss': dice.item(),
            'combined_loss': combined.item(),
            'bce_weight': self.bce_weight,
            'dice_weight': self.dice_weight
        }


class LesionAwareCombinedLoss(nn.Module):
    """
    Combined focal + dice loss with per-channel focal parameters.

    This is designed for single-run multi-channel training where each lesion
    channel can use different focal alpha/gamma settings while still sharing
    one model and one optimization step.
    """

    def __init__(
        self,
        bce_weight: float = 0.4,
        dice_weight: float = 0.6,
        smooth: float = 1e-6,
        focal_gammas: Optional[List[float]] = None,
        focal_alphas: Optional[List[float]] = None,
        channel_weights: Optional[Union[List[float], torch.Tensor]] = None,
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_gammas = focal_gammas
        self.focal_alphas = focal_alphas

        if channel_weights is not None:
            if isinstance(channel_weights, list):
                self.channel_weights = torch.tensor(channel_weights, dtype=torch.float32)
            else:
                self.channel_weights = channel_weights
        else:
            self.channel_weights = None

        self.dice_loss = DiceLoss(smooth=smooth, from_logits=True, reduction='mean')

    def _focal_for_channel(self, channel_idx: int) -> FocalLoss:
        gamma = 2.0
        alpha = 1.0

        if self.focal_gammas is not None:
            if channel_idx >= len(self.focal_gammas):
                raise ValueError("focal_gammas must provide one value per output channel")
            gamma = float(self.focal_gammas[channel_idx])

        if self.focal_alphas is not None:
            if channel_idx >= len(self.focal_alphas):
                raise ValueError("focal_alphas must provide one value per output channel")
            alpha = float(self.focal_alphas[channel_idx])

        return FocalLoss(alpha=alpha, gamma=gamma, from_logits=True, reduction='mean')

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if inputs.shape != targets.shape:
            raise ValueError(f"inputs shape {inputs.shape} must match targets shape {targets.shape}")

        num_channels = inputs.shape[1]

        if self.channel_weights is not None:
            weights = self.channel_weights.to(inputs.device)
            if len(weights) != num_channels:
                raise ValueError(
                    f"Number of channel weights ({len(weights)}) must match number of channels ({num_channels})"
                )
        else:
            weights = torch.ones(num_channels, device=inputs.device)

        total_loss = 0.0
        for c in range(num_channels):
            channel_input = inputs[:, c:c+1, :, :]
            channel_target = targets[:, c:c+1, :, :]

            focal_loss = self._focal_for_channel(c)
            focal = focal_loss(channel_input, channel_target)
            dice = self.dice_loss(channel_input, channel_target)
            channel_loss = self.bce_weight * focal + self.dice_weight * dice
            total_loss += channel_loss * weights[c]

        return total_loss / weights.sum()


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice loss.
    
    Allows different penalties for false positives and false negatives.
    When alpha = beta = 0.5, it reduces to Dice loss.
    
    Args:
        alpha (float): Weight for false positives
        beta (float): Weight for false negatives (alpha + beta should = 1)
        smooth (float): Smoothing factor
        from_logits (bool): Whether input contains logits
    """
    
    def __init__(self, alpha: float = 0.3, beta: float = 0.7, smooth: float = 1e-6, from_logits: bool = True):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
        self.from_logits = from_logits
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate Tversky loss."""
        if self.from_logits:
            inputs = torch.sigmoid(inputs)
        
        # Flatten tensors
        inputs_flat = inputs.view(-1)
        targets_flat = targets.view(-1)
        
        # True positives, false positives, false negatives
        tp = (inputs_flat * targets_flat).sum()
        fp = ((1 - targets_flat) * inputs_flat).sum()
        fn = (targets_flat * (1 - inputs_flat)).sum()
        
        # Tversky index
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        return 1 - tversky


def create_loss_function(
    loss_type: str = 'combined',
    bce_weight: float = 0.3,
    dice_weight: float = 0.7,
    **kwargs
) -> nn.Module:
    """
    Factory function to create loss functions.
    
    Args:
        loss_type (str): Type of loss ('bce', 'dice', 'combined', 'focal', 'tversky')
        bce_weight (float): BCE weight for combined loss
        dice_weight (float): Dice weight for combined loss
        **kwargs: Additional arguments for specific losses
        
    Returns:
        nn.Module: Configured loss function
    """
    if loss_type == 'bce':
        return nn.BCEWithLogitsLoss()
    elif loss_type == 'dice':
        return DiceLoss(**kwargs)
    elif loss_type == 'combined':
        return CombinedLoss(bce_weight=bce_weight, dice_weight=dice_weight, **kwargs)
    elif loss_type == 'focal':
        return FocalLoss(**kwargs)
    elif loss_type == 'tversky':
        return TverskyLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Create sample data
    batch_size, height, width = 4, 256, 256
    inputs = torch.randn(batch_size, 1, height, width)  # Raw logits
    targets = torch.randint(0, 2, (batch_size, 1, height, width)).float()
    
    # Test individual losses
    print("="*50)
    
    # Dice Loss
    dice_loss = DiceLoss()
    dice_val = dice_loss(inputs, targets)
    print(f"Dice Loss: {dice_val:.4f}")
    
    # BCE Loss
    bce_loss = nn.BCEWithLogitsLoss()
    bce_val = bce_loss(inputs, targets)
    print(f"BCE Loss: {bce_val:.4f}")
    
    # Combined Loss
    combined_loss = CombinedLoss(bce_weight=0.3, dice_weight=0.7)
    combined_val = combined_loss(inputs, targets)
    loss_components = combined_loss.get_loss_components(inputs, targets)
    print(f"Combined Loss: {combined_val:.4f}")
    print(f"Loss Components: {loss_components}")
    
    # Focal Loss
    focal_loss = FocalLoss(gamma=2.0)
    focal_val = focal_loss(inputs, targets)
    print(f"Focal Loss: {focal_val:.4f}")
    
    # Test factory function
    print("\nTesting factory function:")
    factory_loss = create_loss_function('combined', bce_weight=0.4, dice_weight=0.6)
    factory_val = factory_loss(inputs, targets)
    print(f"Factory Combined Loss: {factory_val:.4f}")
    
    print("\nAll loss functions working correctly!")