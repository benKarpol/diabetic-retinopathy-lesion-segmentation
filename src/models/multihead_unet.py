"""
Multi-Head U-Net with Transfer Learning for Multi-Lesion Segmentation.

This architecture uses a pre-trained encoder (EfficientNet or ResNet) with 
separate decoder heads for each lesion type to prevent task interference.

Architecture:
    ImageNet Pre-trained Encoder
        ↓
    Shared Feature Extraction
        ↓
        ├─→ Decoder Head 1 → Optic Disc (1 channel)
        ├─→ Decoder Head 2 → Hard Exudates (1 channel)  
        ├─→ Decoder Head 3 → Soft Exudates (1 channel)
        ├─→ Decoder Head 4 → Haemorrhages (1 channel)
        └─→ Decoder Head 5 → Microaneurysms (1 channel)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional
import timm


class DecoderBlock(nn.Module):
    """
    Single decoder block with upsampling and skip connection.
    
    Args:
        in_channels: Number of input channels
        skip_channels: Number of channels from skip connection
        out_channels: Number of output channels
        use_batchnorm: Whether to use batch normalization
    """
    
    def __init__(
        self, 
        in_channels: int, 
        skip_channels: int, 
        out_channels: int,
        use_batchnorm: bool = True
    ):
        super(DecoderBlock, self).__init__()
        
        self.upsample = nn.ConvTranspose2d(
            in_channels, 
            in_channels, 
            kernel_size=2, 
            stride=2
        )
        
        self.conv1 = nn.Conv2d(
            in_channels + skip_channels, 
            out_channels, 
            kernel_size=3, 
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        
        self.conv2 = nn.Conv2d(
            out_channels, 
            out_channels, 
            kernel_size=3, 
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity()
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with skip connection.
        
        Args:
            x: Input tensor from previous layer
            skip: Skip connection from encoder
            
        Returns:
            Upsampled and processed tensor
        """
        x = self.upsample(x)
        
        # Handle size mismatch between x and skip
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        
        # Concatenate skip connection
        x = torch.cat([x, skip], dim=1)
        
        # Double convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        return x


class LesionDecoder(nn.Module):
    """
    Independent decoder head for a single lesion type.
    
    Args:
        encoder_channels: List of channel counts from encoder layers
        decoder_channels: List of channel counts for decoder layers
        use_batchnorm: Whether to use batch normalization
    """
    
    def __init__(
        self,
        encoder_channels: List[int],
        decoder_channels: List[int] = [256, 128, 64, 32],
        use_batchnorm: bool = True
    ):
        super(LesionDecoder, self).__init__()
        
        # Reverse encoder channels for decoder (bottom-up)
        encoder_channels = encoder_channels[::-1]
        
        # Build decoder blocks
        self.blocks = nn.ModuleList()
        
        in_channels = encoder_channels[0]
        for i, out_channels in enumerate(decoder_channels):
            skip_channels = encoder_channels[i + 1] if i + 1 < len(encoder_channels) else 0
            
            self.blocks.append(
                DecoderBlock(
                    in_channels=in_channels,
                    skip_channels=skip_channels,
                    out_channels=out_channels,
                    use_batchnorm=use_batchnorm
                )
            )
            in_channels = out_channels
        
        # Final segmentation head (1x1 conv to 1 channel)
        self.segmentation_head = nn.Conv2d(
            decoder_channels[-1], 
            1, 
            kernel_size=1
        )
    
    def forward(self, encoder_features: List[torch.Tensor]) -> torch.Tensor:
        """
        Forward pass through decoder.
        
        Args:
            encoder_features: List of feature maps from encoder (from shallow to deep)
            
        Returns:
            Segmentation mask (B, 1, H, W)
        """
        # Reverse to go from deep to shallow
        features = encoder_features[::-1]
        
        # Start from deepest features
        x = features[0]
        
        # Progressive upsampling with skip connections
        for i, block in enumerate(self.blocks):
            skip = features[i + 1] if i + 1 < len(features) else torch.zeros_like(x)[:, :0, :, :]
            x = block(x, skip)
        
        # Final segmentation
        x = self.segmentation_head(x)
        
        return x


class MultiHeadUNet(nn.Module):
    """
    Multi-Head U-Net with pre-trained encoder for multi-lesion segmentation.
    
    Uses a shared pre-trained encoder (EfficientNet or ResNet) with separate
    decoder heads for each lesion type to prevent task interference.
    
    Args:
        encoder_name: Name of pre-trained encoder ('efficientnet_b3', 'resnet50', etc.)
        in_channels: Number of input channels (3 for RGB)
        num_lesion_types: Number of lesion types to segment (default: 5)
        pretrained: Whether to load ImageNet pre-trained weights
        freeze_encoder_blocks: Number of initial encoder blocks to freeze (0-4)
        decoder_channels: List of channel counts for decoder layers
    """
    
    def __init__(
        self,
        encoder_name: str = 'efficientnet_b3',
        in_channels: int = 3,
        num_lesion_types: int = 5,
        pretrained: bool = True,
        freeze_encoder_blocks: int = 2,
        decoder_channels: List[int] = [256, 128, 64, 32]
    ):
        super(MultiHeadUNet, self).__init__()
        
        self.num_lesion_types = num_lesion_types
        self.encoder_name = encoder_name
        
        # Load pre-trained encoder
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_channels
        )
        
        # Get encoder output channels at different scales
        with torch.no_grad():
            dummy_input = torch.randn(1, in_channels, 256, 256)
            encoder_features = self.encoder(dummy_input)
            self.encoder_channels = [f.shape[1] for f in encoder_features]
        
        print(f"Encoder: {encoder_name}")
        print(f"Encoder channels at each scale: {self.encoder_channels}")
        
        # Freeze initial encoder blocks if specified
        if freeze_encoder_blocks > 0:
            self._freeze_encoder_blocks(freeze_encoder_blocks)
        
        # Create separate decoder heads for each lesion type
        self.lesion_names = [
            'optic_disc',
            'hard_exudates', 
            'soft_exudates',
            'haemorrhages',
            'microaneurysms'
        ]
        
        self.decoders = nn.ModuleDict()
        for lesion_name in self.lesion_names[:num_lesion_types]:
            self.decoders[lesion_name] = LesionDecoder(
                encoder_channels=self.encoder_channels,
                decoder_channels=decoder_channels,
                use_batchnorm=True
            )
        
        # Count parameters
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        decoder_params = sum(p.numel() for p in self.decoders.parameters())
        total_params = encoder_params + decoder_params
        
        print(f"Model parameters:")
        print(f"  Encoder: {encoder_params:,}")
        print(f"  Decoders ({num_lesion_types}x): {decoder_params:,}")
        print(f"  Total: {total_params:,}")
    
    def _freeze_encoder_blocks(self, num_blocks: int):
        """Freeze the first N blocks of the encoder."""
        # Get encoder stages/blocks
        if hasattr(self.encoder, 'blocks'):
            blocks = self.encoder.blocks
        elif hasattr(self.encoder, 'layers'):
            blocks = self.encoder.layers
        else:
            print("Warning: Could not find encoder blocks to freeze")
            return
        
        # Freeze stem and first N blocks
        if hasattr(self.encoder, 'conv_stem'):
            for param in self.encoder.conv_stem.parameters():
                param.requires_grad = False
        
        for i, block in enumerate(blocks[:num_blocks]):
            for param in block.parameters():
                param.requires_grad = False
        
        frozen_params = sum(p.numel() for p in self.encoder.parameters() if not p.requires_grad)
        total_params = sum(p.numel() for p in self.encoder.parameters())
        print(f"Frozen {num_blocks} encoder blocks: {frozen_params:,}/{total_params:,} params")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through multi-head architecture.
        
        Args:
            x: Input image tensor (B, 3, H, W)
            
        Returns:
            Segmentation masks (B, num_lesion_types, H, W)
        """
        # Get encoder features at multiple scales
        encoder_features = self.encoder(x)
        
        # Pass through each decoder head
        outputs = []
        for lesion_name in self.lesion_names[:self.num_lesion_types]:
            lesion_output = self.decoders[lesion_name](encoder_features)
            outputs.append(lesion_output)
        
        # Stack outputs: (B, num_lesion_types, H, W)
        output = torch.cat(outputs, dim=1)
        
        # Upsample to input size if needed
        if output.shape[2:] != x.shape[2:]:
            output = F.interpolate(
                output, 
                size=x.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        return output
    
    def get_encoder_parameters(self):
        """Get encoder parameters for differential learning rates."""
        return self.encoder.parameters()
    
    def get_decoder_parameters(self):
        """Get decoder parameters for differential learning rates."""
        return self.decoders.parameters()


def test_multihead_unet():
    """Test the multi-head U-Net architecture."""
    print("Testing Multi-Head U-Net...")
    print("="*60)
    
    # Test with different encoders
    for encoder_name in ['efficientnet_b3', 'resnet50']:
        print(f"\nTesting with {encoder_name}:")
        print("-"*60)
        
        model = MultiHeadUNet(
            encoder_name=encoder_name,
            in_channels=3,
            num_lesion_types=5,
            pretrained=False,  # Don't download weights for test
            freeze_encoder_blocks=2,
            decoder_channels=[256, 128, 64, 32]
        )
        
        # Test forward pass
        batch_size = 2
        dummy_input = torch.randn(batch_size, 3, 512, 512)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"\nInput shape:  {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Expected:     ({batch_size}, 5, 512, 512)")
        
        assert output.shape == (batch_size, 5, 512, 512), "Output shape mismatch!"
        print("✅ Forward pass successful!")
    
    print("\n" + "="*60)
    print("All tests passed!")


if __name__ == '__main__':
    test_multihead_unet()
