"""
DeepLabV3+ Binary Segmentation Model

Wraps the segmentation_models_pytorch (SMP) DeepLabV3Plus model for
binary lesion segmentation following the paper approach.

Reference: "Advanced Segmentation of Diabetic Retinopathy Lesions Using DeepLabv3+"

Key features:
- EfficientNet-B3 backbone (paper's choice)
- Binary output (sigmoid activation)
- Encoder-decoder architecture with ASPP
- Pre-trained ImageNet weights
"""

import torch
import torch.nn as nn
from typing import Optional

try:
    import segmentation_models_pytorch as smp
except ImportError:
    raise ImportError(
        "segmentation_models_pytorch not found. Install with:\n"
        "pip install segmentation-models-pytorch"
    )


class DeepLabV3PlusBinary(nn.Module):
    """
    DeepLabV3+ model for binary lesion segmentation.
    
    Wraps SMP's DeepLabV3Plus with appropriate configuration for
    binary retinal lesion segmentation.
    
    Args:
        encoder_name: Backbone encoder ('efficientnet-b3' recommended)
        encoder_weights: 'imagenet' for pretrained weights
        in_channels: Input channels (3 for RGB)
        classes: Output channels (1 for binary)
        activation: Output activation ('sigmoid' for binary classification)
    """
    
    def __init__(
        self,
        encoder_name: str = "efficientnet-b3",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
        activation: Optional[str] = None,
        decoder_attention_type: Optional[str] = None
    ):
        """Initialize DeepLabV3Plus model for binary segmentation."""
        super().__init__()
        
        self.encoder_name = encoder_name
        self.encoder_weights = encoder_weights
        self.in_channels = in_channels
        self.classes = classes
        self.activation = activation
        
        # Create DeepLabV3Plus model from SMP
        # Note: No activation here - we'll use BCEWithLogitsLoss which expects raw logits
        self.model = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            activation=activation,  # None for logits (BCEWithLogitsLoss)
            decoder_attention_type=decoder_attention_type
        )
        
        print(f"\n🏗️  DeepLabV3+ Binary Model Initialized")
        print(f"   Encoder: {encoder_name}")
        print(f"   Weights: {encoder_weights}")
        print(f"   Input: {in_channels} channels")
        print(f"   Output: {classes} channel (binary)")
        print(f"   Activation: {activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor (B, 3, 512, 512)
            
        Returns:
            Output tensor (B, 1, 512, 512) with sigmoid activation
        """
        return self.model(x)
    
    def get_encoder(self) -> nn.Module:
        """Return the encoder for inspection or transfer learning."""
        return self.model.encoder
    
    def freeze_encoder(self, freeze: bool = True):
        """
        Freeze or unfreeze encoder weights.
        
        During training, you might want to freeze early encoder layers
        to preserve pretrained ImageNet features.
        
        Args:
            freeze: Whether to freeze encoder
        """
        for param in self.get_encoder().parameters():
            param.requires_grad = not freeze
        
        status = "frozen" if freeze else "unfrozen"
        print(f"Encoder {status}")
    
    def freeze_encoder_blocks(self, num_blocks: int = 2):
        """
        Freeze first N encoder blocks.
        
        Args:
            num_blocks: Number of blocks to freeze from the beginning
        """
        encoder = self.get_encoder()
        
        # Block indexing depends on the specific encoder
        # For EfficientNet, blocks are in encoder.blocks
        if hasattr(encoder, 'blocks'):
            for i in range(min(num_blocks, len(encoder.blocks))):
                for param in encoder.blocks[i].parameters():
                    param.requires_grad = False
            print(f"Frozen first {num_blocks} encoder blocks")
        else:
            print(f"⚠️  Warning: Could not identify encoder structure for freezing")
    
    @staticmethod
    def count_parameters(model: nn.Module) -> tuple:
        """
        Count trainable and total parameters.
        
        Args:
            model: PyTorch model
            
        Returns:
            (trainable_params, total_params)
        """
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        return trainable, total
    
    def print_model_info(self):
        """Print detailed model information."""
        trainable, total = self.count_parameters(self)
        
        print(f"\n📊 Model Information:")
        print(f"   Trainable params: {trainable:,}")
        print(f"   Total params: {total:,}")
        print(f"   Model size: {(total * 4) / (1024**2):.2f} MB")


class DeepLabV3PlusBinaryMultiHead(nn.Module):
    """
    Multi-head variant with 4 binary decoders for simultaneous training.
    
    Can be useful for joint training of multiple lesion types,
    though separate models are recommended per the paper approach.
    """
    
    def __init__(
        self,
        encoder_name: str = "efficientnet-b3",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        num_lesions: int = 4,
        activation: Optional[str] = None
    ):
        """Initialize multi-head DeepLabV3Plus."""
        super().__init__()
        
        self.encoder_name = encoder_name
        self.num_lesions = num_lesions
        
        # Shared encoder
        self.encoder = smp.DeepLabV3Plus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=1,
            activation=activation
        ).encoder
        
        # Create independent decoders for each lesion
        self.decoders = nn.ModuleList([
            self._create_decoder() for _ in range(num_lesions)
        ])
        
        print(f"\n🏗️  DeepLabV3+ Multi-Head Model ({num_lesions} heads)")
        print(f"   Encoder: {encoder_name}")
        print(f"   Decoders: {num_lesions}")
    
    def _create_decoder(self) -> nn.Module:
        """Create a single decoder head."""
        # Simple decoder chain
        return nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with multi-head architecture.
        
        Args:
            x: Input tensor (B, 3, 512, 512)
            
        Returns:
            Output tensor (B, 4, 512, 512) for 4 lesion types
        """
        # Encode
        features = self.encoder(x)
        
        # Get last feature map
        feature_map = features[-1]  # Depends on encoder
        
        # Pass through each decoder
        outputs = []
        for decoder in self.decoders:
            output = decoder(feature_map)
            outputs.append(output)
        
        # Concatenate outputs
        return torch.cat(outputs, dim=1)
