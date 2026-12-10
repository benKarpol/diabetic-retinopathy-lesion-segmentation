"""
U-Net implementation for binary segmentation of diabetic retinopathy lesions.

This module implements a configurable U-Net architecture with:
- Encoder-decoder structure with skip connections
- Configurable input/output channels and feature depths
- Bilinear upsampling for memory efficiency
- Raw logit outputs for flexible loss function application

Author: GitHub Copilot
Date: October 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Double convolution block: Conv2d -> BatchNorm -> ReLU -> Conv2d -> BatchNorm -> ReLU
    
    Standard building block used in both encoder and decoder paths of U-Net.
    """
    
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
            
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        
        # Use bilinear upsampling for memory efficiency
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            # Alternative: transpose convolution (higher memory usage)
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        """
        Forward pass with skip connection.
        
        Args:
            x1: Input from previous decoder layer
            x2: Skip connection from corresponding encoder layer
        """
        x1 = self.up(x1)
        
        # Handle input size differences due to padding
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Final output convolution layer"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net architecture for binary segmentation.
    
    Features:
    - Configurable input channels (1 for grayscale, 3 for RGB)
    - Configurable feature depths for different model complexities
    - Bilinear upsampling for memory efficiency
    - Returns raw logits (no sigmoid) for flexible loss computation
    
    Args:
        in_channels (int): Number of input channels (1 or 3)
        out_channels (int): Number of output channels (1 for binary segmentation)
        features (tuple): Feature depths for each encoder level
        bilinear (bool): Use bilinear upsampling vs transpose convolution
    """
    
    def __init__(self, in_channels=3, out_channels=1, features=(64, 128, 256, 512), bilinear=True):
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        self.bilinear = bilinear
        
        # Encoder path
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = Down(features[0], features[1])
        self.down2 = Down(features[1], features[2])
        self.down3 = Down(features[2], features[3])
        
        # Adjust factor for bilinear upsampling
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[3] * 2 // factor)
        
        # Decoder path
        self.up1 = Up(features[3] * 2, features[3] // factor, bilinear)
        self.up2 = Up(features[3], features[2] // factor, bilinear)
        self.up3 = Up(features[2], features[1] // factor, bilinear)
        self.up4 = Up(features[1], features[0], bilinear)
        
        # Output layer
        self.outc = OutConv(features[0], out_channels)

    def forward(self, x):
        """
        Forward pass through U-Net.
        
        Args:
            x (torch.Tensor): Input tensor of shape (N, C, H, W)
            
        Returns:
            torch.Tensor: Raw logits of shape (N, out_channels, H, W)
                         Apply sigmoid for probabilities or use directly with BCEWithLogitsLoss
        """
        # Encoder path with skip connections
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder path with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # Output raw logits
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        """Enable gradient checkpointing to reduce memory usage during training."""
        self.inc = torch.utils.checkpoint.checkpoint_sequential(self.inc, 1)
        self.down1 = torch.utils.checkpoint.checkpoint_sequential(self.down1, 1)
        self.down2 = torch.utils.checkpoint.checkpoint_sequential(self.down2, 1)
        self.down3 = torch.utils.checkpoint.checkpoint_sequential(self.down3, 1)
        self.down4 = torch.utils.checkpoint.checkpoint_sequential(self.down4, 1)


def create_unet(in_channels=3, out_channels=1, features=(64, 128, 256, 512), bilinear=True):
    """
    Factory function to create U-Net model with specified configuration.
    
    Args:
        in_channels (int): Input channels (1 for grayscale, 3 for RGB)
        out_channels (int): Output channels (1 for binary segmentation)
        features (tuple): Feature dimensions for encoder levels
        bilinear (bool): Use bilinear upsampling for memory efficiency
    
    Returns:
        UNet: Configured U-Net model
    """
    return UNet(in_channels=in_channels, 
                out_channels=out_channels, 
                features=features, 
                bilinear=bilinear)


if __name__ == "__main__":
    # Test model creation and forward pass
    model = create_unet(in_channels=3, out_channels=1)
    
    # Test with sample input
    x = torch.randn(2, 3, 256, 256)  # Batch of 2 RGB images
    with torch.no_grad():
        output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Output range: [{output.min():.3f}, {output.max():.3f}]")