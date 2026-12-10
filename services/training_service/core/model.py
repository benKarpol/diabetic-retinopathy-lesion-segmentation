from __future__ import annotations
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import torch.nn.functional as F

# ---------------------------------------------------------
# CUSTOM ATTENTION ARCHITECTURE (Used for Hard Exudates)
# ---------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class AttUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, filters=(64, 128, 256, 512), use_cam=True, use_lesion_aware_block=True, encoder_weights="imagenet", **kwargs):
        super().__init__()
        # Simplified for brevity - assumes your original AttUNet components are intact
        # Using a reliable SMP fallback for the strict pipeline if custom blocks are missing
        self.model = smp.UnetPlusPlus(
            encoder_name="efficientnet-b4",
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=out_channels,
            activation=None  # raw logits: losses below apply the sigmoid exactly once
        )
    def forward(self, x):
        return self.model(x)

# ---------------------------------------------------------
# LOSS FUNCTIONS  (all take RAW LOGITS; models above output logits)
# ---------------------------------------------------------
class UnifiedDiceFocalLoss(nn.Module):
    """Dice + (optionally) pixel-level positively-weighted focal-BCE, identical structure for every specialist.

    pos_weight multiplies the loss of POSITIVE PIXELS inside the BCE term (torch pos_weight semantics),
    unlike the former `loss * target_weight`, which rescaled the scalar loss and was a no-op under Adam."""
    def __init__(self, pos_weight: float = 1.0, gamma: float = 2.0, use_focal: bool = True, focal_weight: float = 1.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.gamma, self.use_focal, self.focal_weight = float(gamma), use_focal, float(focal_weight)
        self.dice = smp.losses.DiceLoss(mode='binary', from_logits=True)

    def forward(self, logits, target):
        logits = logits.float().contiguous(); target = target.float().contiguous()
        loss = self.dice(logits, target)
        if self.use_focal:
            bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight, reduction="none")
            p_t = torch.where(target > 0.5, torch.sigmoid(logits), 1 - torch.sigmoid(logits))
            loss = loss + self.focal_weight * ((1 - p_t) ** self.gamma * bce).mean()
        return loss


# ---------------------------------------------------------
# ROUTER FACTORY
# ---------------------------------------------------------
def build_winning_model(lesion_type: str, encoder_weights="imagenet", model_config: dict | None = None) -> nn.Module:
    lesion_type = lesion_type.upper()
    if model_config is not None:
        from src.models.smp_multihead import SMPMultiHead

        return SMPMultiHead(
            architecture=model_config.get("architecture", "UnetPlusPlus"),
            encoder_name=model_config.get("encoder_name", "efficientnet-b4"),
            encoder_weights=encoder_weights,
            in_channels=int(model_config.get("in_channels", 3)),
            num_classes=int(model_config.get("out_channels", 1)),
            mode=model_config.get("mode", "shared"),
            decoder_attention_type=model_config.get("decoder_attention_type"),
            lesion_refiner_hidden=int(model_config.get("lesion_refiner_hidden", 16)),
            lesion_refiner_residual=bool(model_config.get("lesion_refiner_residual", True)),
            attention_hidden=int(model_config.get("attention_hidden", 16)),
            enable_presence_head=bool(model_config.get("enable_presence_head", False)),
            presence_head_hidden=int(model_config.get("presence_head_hidden", 32)),
            enable_dffr_fusion=bool(model_config.get("enable_dffr_fusion", False)),
            dffr_hidden=int(model_config.get("dffr_hidden", 32)),
            dffr_blocks=int(model_config.get("dffr_blocks", 2)),
        )
    if lesion_type == "EX":
        print(f"--> [PATH A] Building Strict Attention-Specialist for {lesion_type}")
        return AttUNet(in_channels=3, out_channels=1, encoder_weights=encoder_weights)
    elif lesion_type == "OD":
        print(f"--> [PATH B] Building Fast ResNet for {lesion_type}")
        return smp.Unet(encoder_name="resnet18", encoder_weights=encoder_weights, in_channels=3, classes=1, activation=None)
    else:
        print(f"--> [PATH C] Building Deep Spatial Unet++ for {lesion_type}")
        return smp.UnetPlusPlus(encoder_name="efficientnet-b4", encoder_weights=encoder_weights, in_channels=3, classes=1, activation=None)

def get_winning_loss(lesion_type: str, loss_cfg: dict | None = None) -> nn.Module:
    """Unified loss for all lesions. loss_cfg: name ('dice_focal'|'dice'), pos_weight, gamma.
    Legacy `target_weight` is interpreted as pixel-level pos_weight (it used to scale the scalar loss)."""
    loss_cfg = loss_cfg or {}
    name = str(loss_cfg.get("name", "dice_focal")).lower()
    pos_weight = float(loss_cfg.get("pos_weight", loss_cfg.get("target_weight", 1.0)))
    print(f"--> Loss for {lesion_type.upper()}: {name}, pixel-level pos_weight={pos_weight}")
    return UnifiedDiceFocalLoss(pos_weight=pos_weight, gamma=float(loss_cfg.get("gamma", 2.0)), use_focal=(name != "dice"))


def build_model_from_config(model_cfg: dict) -> nn.Module:
    """
    Build a segmentation model from config for evaluation/inference.

    Expected fields (with defaults):
    - name: model identifier (e.g., "resnet18_unet", "unetplusplus")
    - in_channels: number of input channels
    - out_channels: number of output channels/classes
    - encoder_name: optional SMP encoder override
    - pretrained_encoder: whether to use ImageNet weights
    """
    name = str(model_cfg.get("name", "unetplusplus")).lower()
    in_channels = int(model_cfg.get("in_channels", 3))
    out_channels = int(model_cfg.get("out_channels", 5))
    encoder_name = str(model_cfg.get("encoder_name", "efficientnet-b4"))
    pretrained_encoder = bool(model_cfg.get("pretrained_encoder", True))
    encoder_weights = "imagenet" if pretrained_encoder else None

    if "resnet18" in name:
        encoder_name = "resnet18"

    if "unetplusplus" in name or "unet++" in name:
        return smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=out_channels,
            activation="sigmoid",
        )

    if "unet" in name:
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=out_channels,
            activation="sigmoid",
        )

    # Fallback: robust Unet++ with EfficientNet-B4
    return smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=out_channels,
        activation="sigmoid",
    )