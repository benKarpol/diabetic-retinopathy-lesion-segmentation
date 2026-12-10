"""
Enhanced SMP Model Creation with Retinal Pretraining Support.

Extends the original smp_multihead.py to support loading domain-specific
pretrained weights instead of ImageNet weights.
"""

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from pathlib import Path
import timm
from typing import Optional, Dict, Any


def load_retinal_pretrained_encoder(encoder_name: str, pretrained_path: str):
    """
    Load encoder weights from retinal domain pretraining.
    
    Args:
        encoder_name: Name of encoder (e.g., 'efficientnet-b4')
        pretrained_path: Path to retinal pretrained checkpoint
        
    Returns:
        Dictionary with encoder state dict
    """
    print(f"Loading retinal pretrained weights from: {pretrained_path}")
    
    checkpoint = torch.load(pretrained_path, map_location='cpu', weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict'] 
    else:
        state_dict = checkpoint
    
    # SMP encoder names use hyphens (efficientnet-b4) while timm uses underscores (efficientnet_b4)
    timm_encoder_name = encoder_name.replace('-', '_')
    temp_model = timm.create_model(timm_encoder_name, pretrained=False, num_classes=5)
    
    # Load the pretrained weights
    temp_model.load_state_dict(state_dict, strict=False)
    
    # Extract encoder state (parameters + buffers, excluding classifier)
    encoder_dict = {}
    for name, tensor in temp_model.state_dict().items():
        if 'classifier' in name or 'fc' in name:
            continue
        encoder_dict[name] = tensor
    
    print(f"Loaded {len(encoder_dict)} encoder parameters from retinal pretraining")
    return encoder_dict, checkpoint.get('best_acc', None)


def create_smp_model_with_retinal_pretraining(
    config: Dict[str, Any],
    retinal_pretrained_path: Optional[str] = None
) -> nn.Module:
    """
    Create SMP model with optional retinal domain pretraining.
    
    Args:
        config: Model configuration dictionary
        retinal_pretrained_path: Path to retinal pretrained encoder weights
        
    Returns:
        Initialized SMP model
    """
    from src.models.smp_multihead import SMPMultiHead
    
    # Extract configuration
    architecture = config.get('architecture', 'UnetPlusPlus')
    encoder_name = config.get('encoder_name', 'efficientnet-b4') 
    num_classes = config.get('num_classes', config.get('out_channels', 5))
    mode = config.get('mode', 'shared')
    decoder_attention_type = config.get('decoder_attention_type', 'scse')
    
    # Determine encoder weights source
    if retinal_pretrained_path and Path(retinal_pretrained_path).exists():
        # Use retinal pretraining - start with no weights, we'll load manually
        encoder_weights = None
        use_retinal = True
        print(f"Using retinal domain pretraining: {retinal_pretrained_path}")
    else:
        # Fall back to ImageNet
        encoder_weights = config.get('encoder_weights', 'imagenet')
        use_retinal = False
        if retinal_pretrained_path:
            print(f"Warning: Retinal pretrained path not found: {retinal_pretrained_path}")
        print(f"Using ImageNet pretraining: {encoder_weights}")
    
    # Create model
    model = SMPMultiHead(
        architecture=architecture,
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=3,
        num_classes=num_classes,
        mode=mode,
        decoder_attention_type=decoder_attention_type,
    )
    
    # Load retinal pretrained weights if available
    if use_retinal:
        try:
            # Load retinal pretrained encoder
            retinal_encoder_dict, pretrain_best_acc = load_retinal_pretrained_encoder(encoder_name, retinal_pretrained_path)
            
            # Apply to model encoder
            if hasattr(model, 'model'):
                # Shared decoder mode
                encoder = model.model.encoder
            else:
                # Multi-head mode
                encoder = model.encoder
            
            # Match and load compatible weights
            encoder_state_dict = encoder.state_dict()
            loaded_keys = []
            
            for name, param in retinal_encoder_dict.items():
                if name in encoder_state_dict and param.shape == encoder_state_dict[name].shape:
                    encoder_state_dict[name] = param
                    loaded_keys.append(name)

            # Fallback: map by ordered tensor shapes when naming conventions differ (timm vs SMP)
            if not loaded_keys:
                src_items = [(k, v) for k, v in retinal_encoder_dict.items()]
                src_idx = 0
                for dst_key in encoder_state_dict.keys():
                    dst_tensor = encoder_state_dict[dst_key]
                    while src_idx < len(src_items):
                        src_key, src_tensor = src_items[src_idx]
                        src_idx += 1
                        if src_tensor.shape == dst_tensor.shape:
                            encoder_state_dict[dst_key] = src_tensor
                            loaded_keys.append(f"{src_key} -> {dst_key}")
                            break
            
            # Load the updated state dict
            encoder.load_state_dict(encoder_state_dict)
            
            print(f"Successfully loaded {len(loaded_keys)} retinal pretrained parameters")
            if pretrain_best_acc is not None:
                print(f"Retinal pretraining best accuracy: {pretrain_best_acc:.2f}%")
            
        except Exception as e:
            print(f"Error loading retinal pretrained weights: {e}")
            print("Falling back to random initialization")
    
    return model


def create_retinal_pretraining_config(
    output_dir: str = "experiments",
    retinal_pretrained_path: Optional[str] = None,
    base_config_path: str = "configs/config_smp_unetpp.json"
) -> Dict[str, Any]:
    """
    Create configuration for Experiment 6 with retinal pretraining + curriculum.
    
    Args:
        output_dir: Directory for experiment outputs
        retinal_pretrained_path: Path to retinal pretrained checkpoint
        base_config_path: Base configuration to extend
        
    Returns:
        Configuration dictionary for curriculum training
    """
    import json
    
    # Load base config
    with open(base_config_path, 'r') as f:
        config = json.load(f)
    
    # Modify for curriculum approach
    config['experiment_name'] = 'exp6_retinal_pretrain_curriculum'
    config['description'] = 'Experiment 6: Retinal domain pretraining + curriculum HE-first learning'
    
    # Model configuration for retinal pretraining
    config['model']['retinal_pretrained_path'] = retinal_pretrained_path
    config['model']['encoder_weights'] = None  # Will be overridden by retinal weights
    
    # Stage 1: OD + HE only (2-channel curriculum)
    config['curriculum'] = {
        'enabled': True,
        'stage1': {
            'channels': ['optic_disc', 'hard_exudates'], 
            'epochs': 50,
            'target_he_dice': 0.75,
            'loss_weights': {'bce': 0.5, 'dice': 0.5},  # Stable losses for anchor task
            'augmentation': 'moderate'  # Less aggressive for recovery
        },
        'stage2': {
            'channels': ['optic_disc', 'hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms'],
            'epochs': 40,
            'encoder_freeze_epochs': 10,  # Protect recovered HE representation
            'loss_weights': {
                'anchor_channels': {'bce': 0.5, 'dice': 0.5},  # OD, HE
                'new_channels': {'focal': 0.4, 'dice': 0.6}    # SE, HA, MA
            }
        },
        'stage3': {
            'epochs': 30,
            'learning_rate': 1e-5,  # Low LR fine-tune
            'description': 'Global fine-tune with all channels'
        }
    }
    
    # Success criteria for curriculum stages
    config['success_criteria'] = {
        'stage1_targets': {
            'optic_disc': 0.94,
            'hard_exudates': 0.75,
            'mean_2channel': 0.845
        },
        'stage2_targets': {
            'hard_exudates': 0.72,  # Maintain most of stage1 recovery
            'mean_5channel': 0.68   # First 5-channel target
        },
        'final_targets': {
            'mean_5channel': 0.72,  # Ultimate curriculum goal
            'all_channels_above': 0.45  # Ensure no channel completely fails
        }
    }
    
    return config