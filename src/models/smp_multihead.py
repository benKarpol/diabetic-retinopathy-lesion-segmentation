"""
SMP-based Multi-Head Segmentation Model.

Uses segmentation_models_pytorch (SMP) with stronger architectures
(UNet++, MAnet) and pretrained encoders for improved accuracy on small datasets.

Supports two modes:
1. Shared decoder: Single SMP model outputs all channels (efficient, shared features)
2. Multi-head: Shared SMP encoder with separate decoder heads per lesion type
3. Lesion-aware: Shared decoder plus lightweight channel-specific refiners
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import List, Optional


class _ResidualFeatureFusionBlock(nn.Module):
    """Lightweight residual feature-fusion block applied on segmentation logits."""

    def __init__(self, channels: int, hidden: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SMPMultiHead(nn.Module):
    """
    SMP-based segmentation model with multi-head or shared decoder.
    
    Args:
        architecture: SMP architecture ('UnetPlusPlus', 'MAnet', 'Unet', 'DeepLabV3Plus')
        encoder_name: Encoder backbone ('efficientnet-b4', 'se_resnext50_32x4d', etc.)
        encoder_weights: Pretrained weights ('imagenet', 'advprop', etc.)
        in_channels: Input image channels (3 for RGB)
        num_classes: Number of output segmentation classes
        mode: 'shared' (single decoder, all classes), 'multihead' (separate decoders),
            or 'lesion_aware' (shared decoder with channel-specific refinement heads)
        decoder_attention_type: Attention type for decoder ('scse' or None)
    """
    
    ARCHITECTURES = {
        'UnetPlusPlus': smp.UnetPlusPlus,
        'MAnet': smp.MAnet,
        'Unet': smp.Unet,
        'DeepLabV3Plus': smp.DeepLabV3Plus,
    }
    
    def __init__(
        self,
        architecture: str = 'UnetPlusPlus',
        encoder_name: str = 'efficientnet-b4',
        encoder_weights: str = 'imagenet',
        in_channels: int = 3,
        num_classes: int = 5,
        mode: str = 'shared',
        decoder_attention_type: Optional[str] = 'scse',
        lesion_refiner_hidden: int = 16,
        lesion_refiner_residual: bool = True,
        attention_hidden: int = 16,
        enable_presence_head: bool = False,
        presence_head_hidden: int = 32,
        enable_dffr_fusion: bool = False,
        dffr_hidden: int = 32,
        dffr_blocks: int = 2,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.mode = mode
        self.encoder_name = encoder_name
        self.lesion_refiner_residual = lesion_refiner_residual
        self.enable_presence_head = enable_presence_head
        self.enable_dffr_fusion = enable_dffr_fusion
        
        arch_cls = self.ARCHITECTURES.get(architecture)
        if arch_cls is None:
            raise ValueError(f"Unknown architecture: {architecture}. Choose from {list(self.ARCHITECTURES.keys())}")
        
        # Common kwargs
        kwargs = dict(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
        )
        
        # Architecture-specific kwargs
        if architecture in ('UnetPlusPlus', 'Unet'):
            kwargs['decoder_attention_type'] = decoder_attention_type
        
        if mode == 'shared':
            # Single model outputs all classes
            self.model = arch_cls(classes=num_classes, **kwargs)

        elif mode == 'lesion_aware':
            # Single shared model outputs all classes, then each channel gets a
            # lightweight per-lesion calibration head using all channel logits.
            self.model = arch_cls(classes=num_classes, **kwargs)
            self.refiners = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(num_classes, lesion_refiner_hidden, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(lesion_refiner_hidden, 1, kernel_size=1),
                )
                for _ in range(num_classes)
            ])

        elif mode == 'lesion_attention':
            # Shared logits with per-channel residual spatial attention gates.
            self.model = arch_cls(classes=num_classes, **kwargs)
            self.attention_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(num_classes, attention_hidden, kernel_size=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(attention_hidden, 1, kernel_size=1),
                    nn.Sigmoid(),
                )
                for _ in range(num_classes)
            ])
            
        elif mode == 'multihead':
            # Shared encoder + separate decoders per class
            # Create first model to get encoder
            self.base_model = arch_cls(classes=1, **kwargs)
            self.encoder = self.base_model.encoder
            
            # Create separate decoder heads
            self.heads = nn.ModuleList()
            for _ in range(num_classes):
                head = arch_cls(classes=1, **kwargs)
                # Remove encoder to save memory, we'll share one
                head.encoder = None
                self.heads.append(head)
        else:
            raise ValueError(f"Unknown mode: {mode}. Choose 'shared', 'multihead', 'lesion_aware', or 'lesion_attention'")

        if self.enable_presence_head:
            self.presence_pool = nn.AdaptiveAvgPool2d(1)
            self.presence_head = nn.Sequential(
                nn.Linear(num_classes, presence_head_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(presence_head_hidden, num_classes),
            )

        if self.enable_dffr_fusion:
            num_blocks = max(1, int(dffr_blocks))
            self.dffr_fusion = nn.Sequential(*[
                _ResidualFeatureFusionBlock(channels=num_classes, hidden=int(dffr_hidden))
                for _ in range(num_blocks)
            ])

    def _apply_output_fusion(self, logits: torch.Tensor) -> torch.Tensor:
        if self.enable_dffr_fusion:
            return self.dffr_fusion(logits)
        return logits
        
        # Print info
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"SMP {architecture} ({mode} mode)")
        print(f"  Encoder: {encoder_name} ({encoder_weights})")
        print(f"  Classes: {num_classes}")
        print(f"  Parameters: {total_params:,} (trainable: {trainable:,})")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            Logits tensor (B, num_classes, H, W)
        """
        if self.mode == 'shared':
            logits = self._apply_output_fusion(self.model(x))
            if not self.enable_presence_head:
                return logits
            pooled = self.presence_pool(logits).flatten(1)
            return logits, self.presence_head(pooled)
        elif self.mode == 'lesion_aware':
            shared_logits = self.model(x)
            outputs = []
            for channel_idx, refiner in enumerate(self.refiners):
                refined = refiner(shared_logits)
                if self.lesion_refiner_residual:
                    refined = refined + shared_logits[:, channel_idx:channel_idx + 1, :, :]
                outputs.append(refined)
            logits = self._apply_output_fusion(torch.cat(outputs, dim=1))
            if not self.enable_presence_head:
                return logits
            pooled = self.presence_pool(logits).flatten(1)
            return logits, self.presence_head(pooled)
        elif self.mode == 'lesion_attention':
            shared_logits = self.model(x)
            outputs = []
            for channel_idx, attn_head in enumerate(self.attention_heads):
                channel_logits = shared_logits[:, channel_idx:channel_idx + 1, :, :]
                gate = attn_head(shared_logits)
                outputs.append(channel_logits * (1.0 + gate))
            logits = self._apply_output_fusion(torch.cat(outputs, dim=1))
            if not self.enable_presence_head:
                return logits
            pooled = self.presence_pool(logits).flatten(1)
            return logits, self.presence_head(pooled)
        else:
            # Shared encoder features
            features = self.encoder(x)
            # Each head decodes independently
            outputs = []
            for head in self.heads:
                out = head.decoder(*features)
                out = head.segmentation_head(out)
                outputs.append(out)
            logits = self._apply_output_fusion(torch.cat(outputs, dim=1))
            if not self.enable_presence_head:
                return logits
            pooled = self.presence_pool(logits).flatten(1)
            return logits, self.presence_head(pooled)
    
    def get_encoder_parameters(self):
        """Get encoder parameters for differential learning rates."""
        if self.mode == 'shared':
            return self.model.encoder.parameters()
        elif self.mode in ('lesion_aware', 'lesion_attention'):
            return self.model.encoder.parameters()
        else:
            return self.encoder.parameters()
    
    def get_decoder_parameters(self):
        """Get decoder parameters for differential learning rates."""
        if self.mode == 'shared':
            params = list(self.model.decoder.parameters())
            params += list(self.model.segmentation_head.parameters())
            if self.enable_presence_head:
                params += list(self.presence_head.parameters())
            if self.enable_dffr_fusion:
                params += list(self.dffr_fusion.parameters())
            return iter(params)
        elif self.mode == 'lesion_aware':
            params = list(self.model.decoder.parameters())
            params += list(self.model.segmentation_head.parameters())
            params += list(self.refiners.parameters())
            if self.enable_presence_head:
                params += list(self.presence_head.parameters())
            if self.enable_dffr_fusion:
                params += list(self.dffr_fusion.parameters())
            return iter(params)
        elif self.mode == 'lesion_attention':
            params = list(self.model.decoder.parameters())
            params += list(self.model.segmentation_head.parameters())
            params += list(self.attention_heads.parameters())
            if self.enable_presence_head:
                params += list(self.presence_head.parameters())
            if self.enable_dffr_fusion:
                params += list(self.dffr_fusion.parameters())
            return iter(params)
        else:
            params = []
            for head in self.heads:
                params += list(head.decoder.parameters())
                params += list(head.segmentation_head.parameters())
            if self.enable_presence_head:
                params += list(self.presence_head.parameters())
            if self.enable_dffr_fusion:
                params += list(self.dffr_fusion.parameters())
            return iter(params)
    
    def freeze_encoder(self, num_layers: int = -1):
        """
        Freeze encoder layers.
        
        Args:
            num_layers: Number of layers to freeze (-1 = freeze all)
        """
        encoder = self.model.encoder if self.mode in ('shared', 'lesion_aware', 'lesion_attention') else self.encoder
        
        if num_layers == -1:
            for param in encoder.parameters():
                param.requires_grad = False
        else:
            # Freeze first N layers
            children = list(encoder.children())
            for child in children[:num_layers]:
                for param in child.parameters():
                    param.requires_grad = False
        
        frozen = sum(1 for p in encoder.parameters() if not p.requires_grad)
        total = sum(1 for p in encoder.parameters())
        print(f"Frozen {frozen}/{total} encoder parameters")
    
    def unfreeze_encoder(self):
        """Unfreeze all encoder parameters."""
        encoder = self.model.encoder if self.mode in ('shared', 'lesion_aware', 'lesion_attention') else self.encoder
        for param in encoder.parameters():
            param.requires_grad = True


def create_smp_model(config: dict) -> SMPMultiHead:
    """
    Create SMP model from config dictionary.
    
    Config keys:
        architecture: str (default: 'UnetPlusPlus')
        encoder_name: str (default: 'efficientnet-b4')
        encoder_weights: str (default: 'imagenet')
        in_channels: int (default: 3)
        out_channels: int (default: 5)
        mode: str (default: 'shared')
        decoder_attention_type: str or None (default: 'scse')
    """
    model_cfg = config.get('model', {})
    
    return SMPMultiHead(
        architecture=model_cfg.get('architecture', 'UnetPlusPlus'),
        encoder_name=model_cfg.get('encoder_name', 'efficientnet-b4'),
        encoder_weights=model_cfg.get('encoder_weights', 'imagenet'),
        in_channels=model_cfg.get('in_channels', 3),
        num_classes=model_cfg.get('out_channels', 5),
        mode=model_cfg.get('mode', 'shared'),
        decoder_attention_type=model_cfg.get('decoder_attention_type', 'scse'),
        lesion_refiner_hidden=model_cfg.get('lesion_refiner_hidden', 16),
        lesion_refiner_residual=model_cfg.get('lesion_refiner_residual', True),
        attention_hidden=model_cfg.get('attention_hidden', 16),
        enable_presence_head=model_cfg.get('enable_presence_head', False),
        presence_head_hidden=model_cfg.get('presence_head_hidden', 32),
        enable_dffr_fusion=model_cfg.get('enable_dffr_fusion', False),
        dffr_hidden=model_cfg.get('dffr_hidden', 32),
        dffr_blocks=model_cfg.get('dffr_blocks', 2),
    )
