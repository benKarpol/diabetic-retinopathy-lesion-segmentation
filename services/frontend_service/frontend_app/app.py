#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local Flask interface for retinal lesion segmentation and review."""

import os
import sys
import io
import base64
import json
import tempfile
from pathlib import Path
from datetime import datetime
import warnings

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename

# Add project root to path
FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = FRONTEND_DIR.parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.models import create_unet
from src.models.multihead_unet import MultiHeadUNet
from services.quantification_service import engine as quant_engine
from services.inference_service.ensemble_engine import CHANNELS as ENSEMBLE_CHANNELS
from services.inference_service.ensemble_engine import _load_single_model, _predict_probs

# Suppress warnings
warnings.filterwarnings('ignore')

# Configuration
PRODUCTION_DIR = PROJECT_ROOT / 'checkpoints'
RESULTS_FOLDER = str(PROJECT_ROOT / 'results')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp'}
MODEL_PATH = str(PRODUCTION_DIR / 'best.pt')  # Preferred production checkpoint
PRODUCTION_POINTER_PATH = PRODUCTION_DIR / 'production_model.json'
PRODUCTION_ENSEMBLE_PATH = PRODUCTION_DIR / 'production_ensemble.json'
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
TRAINING_REQUESTS_DIR = PROJECT_ROOT / 'training_requests'
GENERATED_TRAIN_CONFIG_DIR = PROJECT_ROOT / 'configs' / 'generated'

# Create Flask app
app = Flask(__name__)
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Ensure directories exist
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(TRAINING_REQUESTS_DIR, exist_ok=True)
os.makedirs(GENERATED_TRAIN_CONFIG_DIR, exist_ok=True)

# Global model variable
model = None
device = None
num_channels = None
model_kind = None
active_model_path = MODEL_PATH
ensemble_models = None
ensemble_config = None
ensemble_signature = None
last_inference_profile = {}


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _is_s3_uri(uri):
    return isinstance(uri, str) and uri.strip().lower().startswith('s3://')


def _safe_job_name(name, fallback):
    if not isinstance(name, str):
        return fallback
    cleaned = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in name.strip())
    return cleaned[:80] if cleaned else fallback


def _create_training_request_artifacts(payload):
    request_type = str(payload.get('request_type', 'train')).strip().lower()
    if request_type not in {'train', 'validation'}:
        raise ValueError("request_type must be 'train' or 'validation'")

    dataset_uri = str(payload.get('dataset_uri', '')).strip()
    if not _is_s3_uri(dataset_uri):
        raise ValueError('dataset_uri must be a valid S3 URI (s3://...)')

    labels_uri = str(payload.get('labels_uri', '')).strip() or None
    if labels_uri and not _is_s3_uri(labels_uri):
        raise ValueError('labels_uri must be a valid S3 URI (s3://...) when provided')

    split_manifest_uri = str(payload.get('split_manifest_uri', '')).strip() or None
    if split_manifest_uri and not _is_s3_uri(split_manifest_uri):
        raise ValueError('split_manifest_uri must be a valid S3 URI (s3://...) when provided')

    checkpoint_uri = str(payload.get('checkpoint_uri', '')).strip() or None
    if checkpoint_uri and not _is_s3_uri(checkpoint_uri):
        raise ValueError('checkpoint_uri must be a valid S3 URI (s3://...) when provided')

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_name = _safe_job_name(payload.get('job_name', ''), f'{request_type}_{ts}')
    request_id = f"{base_name}_{ts}"

    hp = {
        'epochs': int(payload.get('epochs', 80)),
        'batch_size': int(payload.get('batch_size', 8)),
        'learning_rate': float(payload.get('learning_rate', 3e-4)),
        'loss': str(payload.get('loss', 'Focal + Dice')),
        'backbone': str(payload.get('backbone', 'UNet++/efficientnet-b4/scSE')),
        'threshold': (float(payload['threshold']) if payload.get('threshold') not in (None, '') else 'per-lesion validation thresholds'),
    }

    generated_config = {
        'request_id': request_id,
        'request_type': request_type,
        'created_at': datetime.now().isoformat(),
        'dataset': {
            'storage': 's3',
            'dataset_uri': dataset_uri,
            'labels_uri': labels_uri,
            'split_manifest_uri': split_manifest_uri,
            'aws_region': str(payload.get('aws_region', '')).strip() or None,
        },
        'model': {
            'arch': hp['backbone'],
            'loss': hp['loss'],
            'threshold': hp['threshold'],
        },
        'training': {
            'epochs': hp['epochs'],
            'batch_size': hp['batch_size'],
            'learning_rate': hp['learning_rate'],
            'mode': request_type,
            'checkpoint_uri': checkpoint_uri,
        },
        'notes': str(payload.get('notes', '')).strip() or None,
    }

    config_path = GENERATED_TRAIN_CONFIG_DIR / f'{request_id}.json'
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(generated_config, f, indent=2)

    request_record = {
        'request_id': request_id,
        'status': 'pending',
        'created_at': datetime.now().isoformat(),
        'request_type': request_type,
        'job_name': base_name,
        'config_path': str(config_path.relative_to(PROJECT_ROOT)).replace('\\', '/'),
        'dataset_uri': dataset_uri,
        'labels_uri': labels_uri,
        'split_manifest_uri': split_manifest_uri,
        'aws_region': generated_config['dataset']['aws_region'],
        'checkpoint_uri': checkpoint_uri,
    }

    request_path = TRAINING_REQUESTS_DIR / f'{request_id}.json'
    with open(request_path, 'w', encoding='utf-8') as f:
        json.dump(request_record, f, indent=2)

    request_record['request_file'] = str(request_path.relative_to(PROJECT_ROOT)).replace('\\', '/')
    return request_record


def _resolve_production_model():
    """Resolve active production checkpoint path and optional architecture hint."""
    architecture = None

    pointer_candidates = [PRODUCTION_POINTER_PATH]
    for pointer_path in pointer_candidates:
        if not pointer_path.exists():
            continue

        with open(pointer_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        checkpoint_path = data.get('checkpoint_path')
        architecture = data.get('architecture')
        if checkpoint_path:
            candidate = Path(checkpoint_path)
            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate
            if candidate.exists():
                return candidate, architecture

    fallback_candidates = [
        Path(MODEL_PATH),
        PRODUCTION_DIR / 'best.pt',
    ]
    for fallback in fallback_candidates:
        if fallback.exists():
            return fallback, architecture

    checked = ', '.join(str(path) for path in pointer_candidates + fallback_candidates)
    raise FileNotFoundError(f"Model checkpoint not found. Checked: {checked}")


def _extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict):
        if 'model' in checkpoint_obj and isinstance(checkpoint_obj['model'], dict):
            return checkpoint_obj['model']
        return checkpoint_obj.get('model_state_dict', checkpoint_obj.get('state_dict', checkpoint_obj))
    return checkpoint_obj


def _infer_efficientnet_encoder(state_dict, default_name='efficientnet-b3'):
    stem_key = 'model.encoder._conv_stem.weight'
    if stem_key not in state_dict:
        return default_name
    out_channels = int(state_dict[stem_key].shape[0])
    if out_channels == 40:
        return 'efficientnet-b3'
    if out_channels == 48:
        return 'efficientnet-b4'
    return default_name


def _normalize_state_dict_candidates(state_dict):
    """Return candidate state_dicts with common training prefixes stripped."""
    if not isinstance(state_dict, dict):
        return [state_dict]

    # Keep tensor-like payload only; drop scalar metadata that may live in the dict.
    tensor_items = {k: v for k, v in state_dict.items() if hasattr(v, 'shape')}
    if not tensor_items:
        tensor_items = state_dict

    candidates = [tensor_items]

    prefixes = ('model.', 'module.', 'module.model.', 'net.')
    current = tensor_items
    for prefix in prefixes:
        if any(k.startswith(prefix) for k in current.keys()):
            stripped = {
                (k[len(prefix):] if k.startswith(prefix) else k): v
                for k, v in current.items()
            }
            candidates.append(stripped)

    # Unique by key signature
    unique = []
    seen = set()
    for cand in candidates:
        sig = tuple(sorted(cand.keys()))
        if sig not in seen:
            seen.add(sig)
            unique.append(cand)
    return unique


def _best_matching_state_dict_for_model(model_obj, state_dict):
    """Pick the candidate state_dict that best matches model keys."""
    model_keys = set(model_obj.state_dict().keys())
    best = None
    best_overlap = -1

    for cand in _normalize_state_dict_candidates(state_dict):
        overlap = len(model_keys.intersection(cand.keys()))
        if overlap > best_overlap:
            best_overlap = overlap
            best = cand

    if best is None:
        return state_dict
    return best


def load_model():
    """Load the trained model (supports multi-head and standard U-Net)."""
    global model, device, num_channels, model_kind, active_model_path
    
    if model is not None:
        return model, device, num_channels
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading model on {device}...")

    model_path, arch_hint = _resolve_production_model()
    active_model_path = str(model_path)

    checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)
    
    # Detect architecture from keys (with optional explicit hint from production_model.json).
    keys = list(state_dict.keys())
    has_multihead = any(key.startswith('decoders.') for key in keys)
    has_deeplab_aspp = any('model.decoder.aspp' in key for key in keys)
    has_smp_unetpp = any('model.decoder.blocks.x_0_0' in key for key in keys)

    detected_arch = 'unet'
    if has_multihead:
        detected_arch = 'multihead'
    elif has_deeplab_aspp:
        detected_arch = 'deeplabv3plus_binary'
    elif has_smp_unetpp:
        detected_arch = 'smp_unetpp'

    if isinstance(arch_hint, str) and arch_hint.lower() in {
        'multihead', 'deeplabv3plus_binary', 'smp_unetpp', 'unet'
    }:
        detected_arch = arch_hint.lower()
    
    state_dict_to_load = state_dict

    if detected_arch == 'deeplabv3plus_binary':
        print("Loading DeepLabV3+ Binary...")
        from src.models.deeplabv3plus_binary import DeepLabV3PlusBinary
        encoder_name = _infer_efficientnet_encoder(state_dict, default_name='efficientnet-b3')
        model = DeepLabV3PlusBinary(
            encoder_name=encoder_name,
            encoder_weights='imagenet',
            in_channels=3,
            classes=1,
            activation=None,
        )
        num_channels = 1
        model_kind = 'deeplabv3plus_binary'
    elif detected_arch == 'smp_unetpp':
        print("Loading SMP UNet++...")
        import segmentation_models_pytorch as smp
        encoder_name = _infer_efficientnet_encoder(state_dict, default_name='efficientnet-b4')
        seg_head_key = 'model.segmentation_head.2.weight'
        classes = int(state_dict[seg_head_key].shape[0]) if seg_head_key in state_dict else 5
        model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights='imagenet',
            in_channels=3,
            classes=classes,
            activation=None,
            decoder_attention_type='scse'
        )
        num_channels = classes
        model_kind = 'smp_unetpp'
        state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict)
    elif detected_arch == 'multihead':
        print("Loading Multi-Head U-Net...")
        model = MultiHeadUNet(in_channels=3, encoder_name='efficientnet_b3', pretrained=False)
        num_channels = 5
        model_kind = 'multihead_unet'
    else:
        # Check output channels
        if 'outc.conv.weight' in state_dict:
            num_channels = state_dict['outc.conv.weight'].shape[0]
        else:
            num_channels = 5  # Default to 5-channel
        
        print(f"Loading Standard U-Net ({num_channels} channels)...")
        model = create_unet(in_channels=3, out_channels=num_channels)
        model_kind = 'unet'
    
    state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict_to_load)

    try:
        model.load_state_dict(state_dict_to_load, strict=True)
    except RuntimeError as strict_err:
        # Fallback for slight key mismatches while preserving runtime availability.
        model.load_state_dict(state_dict_to_load, strict=False)
        print(f"Warning: non-strict checkpoint load due to key mismatch: {strict_err}")
    
    model.to(device)
    model.eval()
    
    print(f"Model loaded successfully! ({num_channels} output channels, kind={model_kind})")
    print(f"Active model path: {active_model_path}")
    return model, device, num_channels


def load_production_ensemble():
    """Load production ensemble models once and keep them cached in memory."""
    global ensemble_models, ensemble_config, ensemble_signature, device

    def _build_production_ensemble_from_checkpoints():
        channel_file_map = {
            'optic_disc': 'OD_best.pt',
            'hard_exudates': 'EX_best.pt',
            'soft_exudates': 'SE_best.pt',
            'haemorrhages': 'HE_best.pt',
            'microaneurysms': 'MA_best.pt',
        }

        models_cfg = {}
        channel_policy = {}
        missing_channels = []
        thresholds_file = os.environ.get('DR_THRESHOLDS_FILE') or (PROJECT_ROOT / 'services' / 'inference_service' / 'thresholds_direct.json')
        input_sizes = json.load(open(thresholds_file)).get('input_size_by_channel', {})
        # Standard-named copies of the evaluated checkpoints (EX_best.pt = hard exudates, HE_best.pt = haemorrhages)
        standard_dir = Path(os.environ['DR_STANDARD_CKPT_DIR']) if os.environ.get('DR_STANDARD_CKPT_DIR') else PRODUCTION_DIR / 'standard'  # override: clean-protocol checkpoints

        for channel_name, filename in channel_file_map.items():
            ckpt_path = standard_dir / filename
            if not ckpt_path.exists():
                missing_channels.append(f"{channel_name} -> {filename}")
                continue

            models_cfg[channel_name] = {
                'checkpoint_path': str(ckpt_path.relative_to(PROJECT_ROOT)).replace('\\', '/'),
                'architecture': 'auto',
                'input_size': int(input_sizes.get(channel_name, 512)),
            }
            channel_policy[channel_name] = channel_name

        if missing_channels:
            missing_text = ', '.join(missing_channels)
            raise FileNotFoundError(
                f"Missing production per-channel checkpoints in {PRODUCTION_DIR}: {missing_text}"
            )

        return {
            'description': 'Auto-generated production ensemble from checkpoints/production/*.pt',
            'models': models_cfg,
            'channel_policy': channel_policy,
            'default_threshold': 0.5,
            # DR_THRESHOLD_MODE=val (default): validation-calibrated per-lesion thresholds of the evaluated direct-512 pipeline;
            # DR_THRESHOLD_MODE=0.5: plain 0.5 for every lesion.
            'threshold_by_channel': ({} if os.environ.get('DR_THRESHOLD_MODE', 'val') == '0.5' else
                                     json.load(open(os.environ.get('DR_THRESHOLDS_FILE') or (PROJECT_ROOT / 'services' / 'inference_service' / 'thresholds_direct.json')))['threshold_by_channel']),
        }, 'checkpoints/standard (auto)'

    def _resolve_ensemble_config():
        try:
            return _build_production_ensemble_from_checkpoints()
        except FileNotFoundError:
            pass

        if PRODUCTION_ENSEMBLE_PATH.exists():
            with open(PRODUCTION_ENSEMBLE_PATH, 'r', encoding='utf-8') as f:
                return json.load(f), str(PRODUCTION_ENSEMBLE_PATH)

        raise FileNotFoundError(
            "Model weights not found in checkpoints/standard/. Download the released weights first: python scripts/download_weights.py"
        )

    def _build_signature(cfg, cfg_source):
        sig = []
        if cfg_source.endswith('(auto)'):
            sig.append(cfg_source)
        else:
            cfg_path = Path(cfg_source)
            if cfg_path.exists():
                sig.append(f"{cfg_path}:{cfg_path.stat().st_mtime_ns}")
            else:
                sig.append(f"{cfg_source}:missing")

        for model_cfg in cfg.get('models', {}).values():
            ckpt = model_cfg.get('checkpoint_path', '')
            ckpt_path = Path(ckpt)
            if not ckpt_path.is_absolute():
                ckpt_path = PROJECT_ROOT / ckpt_path
            if ckpt_path.exists():
                sig.append(f"{ckpt_path}:{ckpt_path.stat().st_mtime_ns}")
            else:
                sig.append(f"{ckpt_path}:missing")
        return '|'.join(sig)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    candidate_cfg, ensemble_source = _resolve_ensemble_config()

    candidate_signature = _build_signature(candidate_cfg, ensemble_source)
    if (
        ensemble_models is not None
        and ensemble_config is not None
        and ensemble_signature == candidate_signature
    ):
        return ensemble_models, ensemble_config, device

    default_threshold = float(candidate_cfg.get('default_threshold', 0.5))
    channel_policy = candidate_cfg.get('channel_policy', {})
    required_sources = {str(v) for v in channel_policy.values() if v}
    if not required_sources:
        required_sources = set(candidate_cfg.get('models', {}).keys())

    loaded_models = {}
    load_errors = []
    for name, model_cfg in candidate_cfg.get('models', {}).items():
        if name not in required_sources:
            continue
        try:
            loaded_models[name] = _load_single_model(model_cfg, default_threshold, device)
        except Exception as e:
            load_errors.append(f"{name}: {e}")

    if not loaded_models:
        reason = '; '.join(load_errors) if load_errors else 'No models were configured to load.'
        # If a checkpoint is updated while being written, keep serving prior cache.
        if ensemble_models is not None and ensemble_config is not None:
            print(f"Production ensemble reload deferred: {reason}")
            return ensemble_models, ensemble_config, device
        raise RuntimeError(f"No production ensemble models could be loaded. {reason}")

    if load_errors:
        print(f"Production ensemble partial load: {'; '.join(load_errors)}")

    ensemble_models = loaded_models
    ensemble_config = candidate_cfg
    ensemble_signature = candidate_signature

    print(f"Production ensemble loaded ({len(ensemble_models)} model(s)) from: {ensemble_source}")
    return ensemble_models, ensemble_config, device


def get_active_inference_profile():
    """Return details about the latest inference routing used by segment_image."""
    return last_inference_profile if isinstance(last_inference_profile, dict) else {}


def segment_image(image_path, threshold=0.5):
    """
    Segment all lesion types from retinal image (5-channel model).
    
    Returns:
        masks: dict with individual lesion type masks
        original_size: tuple (width, height)
    """
    global last_inference_profile

    img = Image.open(image_path).convert('RGB')
    original_size = img.size  # (width, height)

    try:
        loaded_models, cfg, ensemble_device = load_production_ensemble()
        channel_policy = cfg.get('channel_policy', {})
        models_cfg = cfg.get('models', {})

        probs_cache = {}
        for name, loaded in loaded_models.items():
            probs_cache[name] = _predict_probs(loaded, img, ensemble_device)

        masks = {}
        profile_channels = {}
        for idx, channel_name in enumerate(ENSEMBLE_CHANNELS):
            source = channel_policy.get(channel_name, 'fallback_multichannel')
            if source not in loaded_models:
                masks[channel_name] = np.zeros((512, 512), dtype=np.uint8)
                profile_channels[channel_name] = {
                    'enabled': False,
                    'reason': f"Source '{source}' is unavailable"
                }
                continue

            mdl = loaded_models[source]
            probs = probs_cache[source]
            channel_prob = probs[0] if probs.shape[0] == 1 else probs[idx]
            # validation-calibrated per-lesion threshold (same rule as ensemble_engine.run_inference); falls back to the model threshold
            channel_threshold = float(cfg.get('threshold_by_channel', {}).get(channel_name, mdl.threshold))
            masks[channel_name] = (channel_prob >= channel_threshold).astype(np.uint8)
            source_cfg = models_cfg.get(source, {})
            profile_channels[channel_name] = {
                'enabled': True,
                'source': source,
                'architecture': source_cfg.get('architecture', mdl.kind),
                'threshold': channel_threshold,
                'input_size': int(getattr(mdl, 'input_size', 512)),
                'checkpoint_path': source_cfg.get('checkpoint_path', ''),
            }

        last_inference_profile = {
            'mode': 'ensemble',
            'default_threshold': float(cfg.get('default_threshold', 0.5)),
            'channels': profile_channels,
        }

        return masks, original_size
    except Exception as e:
        print(f"Ensemble inference fallback triggered: {e}")

        # In production-per-channel mode, do not attempt single-model fallback unless it exists.
        if not Path(MODEL_PATH).exists():
            raise RuntimeError(
                f"Ensemble inference failed and no single-model checkpoint exists at {MODEL_PATH}. "
                f"Original error: {e}"
            ) from e

    model, model_device, _ = load_model()

    img_resized = img.resize((512, 512), Image.BILINEAR)
    img_tensor = torch.from_numpy(np.array(img_resized)).permute(2, 0, 1).float() / 255.0
    if model_kind == 'deeplabv3plus_binary':
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_tensor = (img_tensor - mean) / std
    img_tensor = img_tensor.unsqueeze(0).to(model_device)

    with torch.no_grad():
        output = torch.sigmoid(model(img_tensor))

    channel_names = ['optic_disc', 'hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']
    masks = {}
    profile_channels = {}
    for i, name in enumerate(channel_names):
        if i < output.shape[1]:
            mask = output[0, i].cpu().numpy()
            masks[name] = (mask > threshold).astype(np.uint8)
            profile_channels[name] = {
                'enabled': True,
                'source': 'single_model',
                'architecture': model_kind,
                'threshold': float(threshold),
                'checkpoint_path': active_model_path,
            }
        else:
            masks[name] = np.zeros((512, 512), dtype=np.uint8)
            profile_channels[name] = {
                'enabled': False,
                'reason': 'Channel unavailable in loaded single model',
            }

    last_inference_profile = {
        'mode': 'single_checkpoint_fallback',
        'default_threshold': float(threshold),
        'channels': profile_channels,
    }

    return masks, original_size


def estimate_fovea_center(optic_disc_center, optic_disc_radius, image_width):
    """
    Estimate the fovea center based on optic disc location.
    
    Algorithm:
    - If OD x-coordinate is in left half of image -> Left Eye (OS), fovea is to the RIGHT of OD
    - If OD x-coordinate is in right half of image -> Right Eye (OD), fovea is to the LEFT of OD
    - Horizontal offset: 2.5 * disc diameter (temporal direction)
    - Vertical offset: 0.35 * disc diameter inferiorly
    
    Returns:
        tuple: (fovea_x, fovea_y), eye_laterality ('OS' or 'OD')
    """
    od_x, od_y = optic_disc_center
    
    # Determine eye laterality based on OD position
    if od_x < image_width / 2:
        # Left Eye (OS) - Fovea is to the RIGHT of OD
        eye_laterality = 'OS'
        fovea_x = od_x + 5.0 * optic_disc_radius
    else:
        # Right Eye (OD) - Fovea is to the LEFT of OD
        eye_laterality = 'OD'
        fovea_x = od_x - 5.0 * optic_disc_radius
    
    # Vertical offset (slightly inferior/below OD center)
    fovea_y = od_y + 0.7 * optic_disc_radius
    
    return (int(fovea_x), int(fovea_y)), eye_laterality


def classify_risk_zone(distance_dd):
    """
    Classify a neutral distance zone from the fovea in Disc Diameters (DD).
    
    Args:
        distance_dd: Distance from fovea in disc diameter units
    
    Returns:
        dict with zone name and display color
    """
    if distance_dd <= 1:
        return {
            'zone': 'Zone 1',
            'risk': 'Zone 1',
            'risk_level': 1,
            'color': '#ef4444',  # Red
            'description': 'Distance from fovea is at most 1 DD'
        }
    elif distance_dd <= 2:
        return {
            'zone': 'Zone 2',
            'risk': 'Zone 2',
            'risk_level': 2,
            'color': '#f97316',  # Orange
            'description': 'Distance from fovea is greater than 1 DD and at most 2 DD'
        }
    elif distance_dd <= 3:
        return {
            'zone': 'Zone 3',
            'risk': 'Zone 3',
            'risk_level': 3,
            'color': '#eab308',  # Yellow
            'description': 'Distance from fovea is greater than 2 DD and at most 3 DD'
        }
    else:
        return {
            'zone': 'Zone 4',
            'risk': 'Zone 4',
            'risk_level': 4,
            'color': '#22c55e',  # Green
            'description': 'Distance from fovea is greater than 3 DD'
        }


def calculate_fovea_risk_zones(masks, optic_disc_center, optic_disc_radius, image_width):
    """
    Calculate lesion distance zones from the estimated fovea.
    
    Args:
        masks: dict with lesion type masks
        optic_disc_center: (x, y) tuple of OD center
        optic_disc_radius: radius of optic disc in pixels
        image_width: width of the image in pixels
    
    Returns:
        dict with fovea info and distance-zone distribution for each lesion type
    """
    from scipy import ndimage
    
    # Estimate fovea center
    fovea_center, eye_laterality = estimate_fovea_center(
        optic_disc_center, optic_disc_radius, image_width
    )
    
    # Disc diameter in pixels (for distance calculation)
    disc_diameter_px = 2 * optic_disc_radius
    
    results = {
        'fovea_center': {'x': fovea_center[0], 'y': fovea_center[1]},
        'eye_laterality': eye_laterality,
        'optic_disc_center': {'x': optic_disc_center[0], 'y': optic_disc_center[1]},
        'optic_disc_radius': float(optic_disc_radius),
        'disc_diameter_px': float(disc_diameter_px),
        'lesions': {}
    }
    
    # Analyze each lesion type
    lesion_types = ['hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']
    
    for lesion_type in lesion_types:
        if lesion_type not in masks:
            continue
            
        mask = masks[lesion_type]
        fovea_x, fovea_y = fovea_center
        pad_top = max(0, -fovea_y)
        pad_bottom = max(0, fovea_y - mask.shape[0] + 1)
        pad_left = max(0, -fovea_x)
        pad_right = max(0, fovea_x - mask.shape[1] + 1)
        distance_input = np.ones(
            (mask.shape[0] + pad_top + pad_bottom, mask.shape[1] + pad_left + pad_right),
            dtype=bool,
        )
        distance_input[fovea_y + pad_top, fovea_x + pad_left] = False
        distance_map = ndimage.distance_transform_edt(distance_input)
        distance_to_fovea = distance_map[
            pad_top : pad_top + mask.shape[0],
            pad_left : pad_left + mask.shape[1],
        ]
        
        # Find individual lesions
        labeled, num_lesions = ndimage.label(mask)
        
        zone_distribution = {
            f'zone_{zone_number}': {'count': 0, 'area_pixels': 0, 'lesion_ids': []}
            for zone_number in range(1, 5)
        }
        
        lesion_details = []
        closest_distance_dd = float('inf')
        closest_lesion_zone = None
        
        for i in range(1, num_lesions + 1):
            lesion_coords = np.argwhere(labeled == i)
            if len(lesion_coords) == 0:
                continue
            
            # Keep the centroid for display; classify by the nearest lesion pixel.
            centroid_y, centroid_x = lesion_coords.mean(axis=0)

            component_mask = labeled == i
            distance_px = float(distance_to_fovea[component_mask].min())
            
            # Convert to disc diameter units
            distance_dd = distance_px / disc_diameter_px if disc_diameter_px > 0 else 0
            
            # Classify the nearest-pixel distance zone.
            zone_info = classify_risk_zone(distance_dd)
            zone_key = zone_info['zone'].lower().replace(' ', '_')
            
            # Track closest lesion to fovea
            if distance_dd < closest_distance_dd:
                closest_distance_dd = distance_dd
                closest_lesion_zone = zone_info
            
            # Update zone distribution
            lesion_area = len(lesion_coords)
            zone_distribution[zone_key]['count'] += 1
            zone_distribution[zone_key]['area_pixels'] += lesion_area
            zone_distribution[zone_key]['lesion_ids'].append(i)
            
            lesion_details.append({
                'id': i,
                'centroid': {'x': float(centroid_x), 'y': float(centroid_y)},
                'distance_px': float(distance_px),
                'distance_dd': float(distance_dd),
                'zone': zone_info['zone'],
                'risk': zone_info['risk'],
                'area_pixels': int(lesion_area)
            })
        
        # Calculate overall risk for this lesion type
        if closest_lesion_zone:
            overall_risk = closest_lesion_zone
        else:
            overall_risk = {'zone': 'N/A', 'risk': 'No lesions detected', 'risk_level': 0}
        
        results['lesions'][lesion_type] = {
            'total_count': num_lesions,
            'zone_distribution': zone_distribution,
            'closest_distance_dd': float(closest_distance_dd) if closest_distance_dd != float('inf') else 0,
            'overall_risk': overall_risk,
            'lesion_details': lesion_details[:50]  # Limit to first 50 for performance
        }
    
    return results


def create_optic_disc_heuristic(lesion_mask):
    """Create optic disc mask using brightness-based heuristic."""
    # Simple circular region in typical optic disc location
    h, w = lesion_mask.shape
    y, x = np.ogrid[:h, :w]
    center_y, center_x = h // 2, w // 3  # Typical location
    radius = min(h, w) // 8
    circle_mask = ((x - center_x) ** 2 + (y - center_y) ** 2 <= radius ** 2).astype(np.uint8)
    return circle_mask


def quantify_lesions(masks, original_size):
    """
    Calculate comprehensive physical measurements from masks.
    
    Returns:
        dict with detailed measurements
    """
    from scipy import ndimage
    
    lesion_mask = masks['lesions']
    optic_disc_mask = masks['optic_disc']
    
    # Scale factor (optic disc diameter ≈ 1.8mm)
    od_props = ndimage.measurements.label(optic_disc_mask)
    od_pixels = np.sum(optic_disc_mask > 0)
    od_diameter_px = 2 * np.sqrt(od_pixels / np.pi) if od_pixels > 0 else 1
    scale_factor = 1.8 / od_diameter_px if od_diameter_px > 0 else 0.0028
    
    # Lesion measurements
    labeled_lesions, num_lesions = ndimage.label(lesion_mask)
    total_lesion_pixels = np.sum(lesion_mask > 0)
    total_lesion_area_mm2 = total_lesion_pixels * (scale_factor ** 2)
    
    # Individual lesion areas
    lesion_areas_px = []
    lesion_areas_mm2 = []
    if num_lesions > 0:
        lesion_sizes = ndimage.sum(lesion_mask, labeled_lesions, range(1, num_lesions + 1))
        lesion_areas_px = lesion_sizes.tolist()
        lesion_areas_mm2 = [size * (scale_factor ** 2) for size in lesion_sizes]
        largest_lesion_mm2 = max(lesion_areas_mm2)
        largest_lesion_px = max(lesion_areas_px)
    else:
        largest_lesion_mm2 = 0
        largest_lesion_px = 0
    
    # Distance to optic disc
    if np.sum(optic_disc_mask) > 0 and np.sum(lesion_mask) > 0:
        od_coords = np.argwhere(optic_disc_mask > 0)
        lesion_coords = np.argwhere(lesion_mask > 0)
        od_center = od_coords.mean(axis=0)
        
        distances = np.linalg.norm(lesion_coords - od_center, axis=1)
        avg_distance_px = distances.mean()
        min_distance_px = distances.min()
        max_distance_px = distances.max()
        avg_distance_mm = avg_distance_px * scale_factor
        min_distance_mm = min_distance_px * scale_factor
        max_distance_mm = max_distance_px * scale_factor
    else:
        avg_distance_mm = 0
        min_distance_mm = 0
        max_distance_mm = 0
        avg_distance_px = 0
        min_distance_px = 0
        max_distance_px = 0
    
    # Severity assessment
    if total_lesion_area_mm2 < 2.0:
        severity = "MILD"
        severity_desc = "Minimal lesion coverage"
        interpretation = "Minimal lesion burden. Continue routine monitoring."
        recommendation = "Monitor progression with follow-up imaging in 6-12 months."
    elif total_lesion_area_mm2 < 5.0:
        severity = "MODERATE"
        severity_desc = "Moderate lesion coverage"
        interpretation = "Moderate lesion burden. Recommend follow-up in 3-6 months."
        recommendation = "Consider treatment options. Follow-up in 3-6 months recommended."
    elif total_lesion_area_mm2 < 10.0:
        severity = "SEVERE"
        severity_desc = "Extensive lesion coverage"
        interpretation = "Significant lesion burden. Close monitoring recommended."
        recommendation = "Close monitoring required. Consider treatment. Follow-up in 1-3 months."
    else:
        severity = "CRITICAL"
        severity_desc = "Critical lesion coverage"
        interpretation = "Extensive lesion burden. Immediate clinical attention advised."
        recommendation = "Immediate clinical attention advised. Consider urgent treatment."
    
    # Location analysis
    if avg_distance_mm > 0:
        location_desc = f"Lesions are located at an average distance of {avg_distance_mm:.2f} mm from the optic disc. The closest lesion is {min_distance_mm:.2f} mm away, and the farthest is {max_distance_mm:.2f} mm away."
    else:
        location_desc = "Unable to determine spatial distribution."
    
    return {
        # Basic measurements
        'total_area_mm2': round(total_lesion_area_mm2, 3),
        'total_area_pixels': int(total_lesion_pixels),
        'num_lesions': int(num_lesions),
        'largest_lesion_mm2': round(largest_lesion_mm2, 3),
        'largest_lesion_pixels': int(largest_lesion_px) if num_lesions > 0 else 0,
        
        # Distance measurements
        'avg_distance_mm': round(avg_distance_mm, 2),
        'min_distance_mm': round(min_distance_mm, 2),
        'max_distance_mm': round(max_distance_mm, 2),
        'avg_distance_pixels': round(avg_distance_px, 1) if avg_distance_px > 0 else 0,
        'min_distance_pixels': round(min_distance_px, 1) if min_distance_px > 0 else 0,
        'max_distance_pixels': round(max_distance_px, 1) if max_distance_px > 0 else 0,
        
        # Reference measurements
        'optic_disc_diameter_mm': 1.8,
        'optic_disc_diameter_pixels': round(od_diameter_px, 1),
        'scale_factor': round(scale_factor, 6),
        
        # Assessment
        'severity': severity,
        'severity_description': severity_desc,
        'interpretation': interpretation,
        'recommendation': recommendation,
        'location_analysis': location_desc,
        
        # Individual lesion data
        'individual_lesion_areas_mm2': [round(a, 3) for a in lesion_areas_mm2[:20]],  # Top 20
        'individual_lesion_areas_pixels': [int(a) for a in lesion_areas_px[:20]]  # Top 20
    }


def create_visualization(image_path, masks, measurements):
    """
    Create beautiful 2x2 grid visualization.
    
    Returns:
        BytesIO object with PNG image
    """
    # Load original image
    img = Image.open(image_path).convert('RGB')
    img_array = np.array(img)
    
    # Resize masks to original size
    lesion_mask = Image.fromarray((masks['lesions'] * 255).astype(np.uint8))
    lesion_mask = lesion_mask.resize(img.size, Image.NEAREST)
    lesion_mask = np.array(lesion_mask) > 0
    
    optic_disc_mask = Image.fromarray((masks['optic_disc'] * 255).astype(np.uint8))
    optic_disc_mask = optic_disc_mask.resize(img.size, Image.NEAREST)
    optic_disc_mask = np.array(optic_disc_mask) > 0
    
    # Create simple overlay visualization (just the detection overlay)
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    
    overlay = img_array.copy()
    overlay[lesion_mask] = [0, 255, 255]  # Cyan for lesions
    overlay[optic_disc_mask] = [255, 255, 0]  # Yellow for optic disc
    
    ax.imshow(overlay)
    ax.set_title('Detection Overlay', fontsize=16, fontweight='bold', pad=20)
    ax.axis('off')
    
    # Create legend
    lesion_patch = mpatches.Patch(color='cyan', label='Lesions (Hard Exudates)')
    od_patch = mpatches.Patch(color='yellow', label='Optic Disc')
    ax.legend(handles=[lesion_patch, od_patch], loc='upper right', fontsize=12, framealpha=0.9)
    
    plt.tight_layout()
    
    # Save to BytesIO
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close(fig)
    
    return buf


def create_mask_visualization(masks, original_size):
    """
    Create lesion mask visualization.
    
    Returns:
        BytesIO object with PNG image
    """
    lesion_mask = Image.fromarray((masks['lesions'] * 255).astype(np.uint8))
    lesion_mask = lesion_mask.resize(original_size, Image.NEAREST)
    lesion_array = np.array(lesion_mask)
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 10), facecolor='black')
    ax.imshow(lesion_array, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    ax.set_title('Lesion Mask (Binary)', fontsize=16, fontweight='bold', color='white', pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='black')
    buf.seek(0)
    plt.close(fig)
    
    return buf


def create_distance_visualization(image_path, masks, measurements):
    """
    Create visualization showing distances from lesions to optic disc.
    
    Returns:
        BytesIO object with PNG image
    """
    from scipy import ndimage
    
    img = Image.open(image_path).convert('RGB')
    img_array = np.array(img)
    
    # Resize masks
    lesion_mask = Image.fromarray((masks['lesions'] * 255).astype(np.uint8))
    lesion_mask = lesion_mask.resize(img.size, Image.NEAREST)
    lesion_mask = np.array(lesion_mask) > 0
    
    optic_disc_mask = Image.fromarray((masks['optic_disc'] * 255).astype(np.uint8))
    optic_disc_mask = optic_disc_mask.resize(img.size, Image.NEAREST)
    optic_disc_mask = np.array(optic_disc_mask) > 0
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    
    # Show original image
    ax.imshow(img_array)
    
    # Create overlay with lesions and optic disc visible
    overlay = np.zeros((*img_array.shape[:2], 4))
    overlay[lesion_mask] = [0, 0.8, 0.9, 0.5]  # Medical teal for lesions
    overlay[optic_disc_mask] = [1, 0.85, 0, 0.6]  # Soft amber for optic disc
    ax.imshow(overlay)
    
    # Initialize num_lesions
    num_lesions = 0
    
    # Get OD center
    if np.sum(optic_disc_mask) > 0:
        od_coords = np.argwhere(optic_disc_mask > 0)
        od_center = od_coords.mean(axis=0)
        
        # Plot optic disc
        ax.plot(od_center[1], od_center[0], 'o', markersize=18, 
               color='#FFA500', markeredgecolor='#FF8C00', markeredgewidth=3, 
               label='Optic Disc Center', zorder=20)
        
        # Get lesion centroids and draw distance lines to ALL lesions
        labeled_lesions, num_lesions = ndimage.label(lesion_mask)
        
        if num_lesions > 0:
            min_distance_val = measurements['min_distance_mm']
            
            # Draw lines to all lesions
            for i in range(1, num_lesions + 1):
                lesion_coords = np.argwhere(labeled_lesions == i)
                if len(lesion_coords) > 0:
                    centroid = lesion_coords.mean(axis=0)
                    distance_px = np.linalg.norm(centroid - od_center)
                    distance_mm = distance_px * measurements['scale_factor']
                    
                    # Highlight minimum distance in medical green, others in soft blue
                    is_min = abs(distance_mm - min_distance_val) < 0.01
                    color = '#10B981' if is_min else '#3B82F6'  # Medical green / soft blue
                    alpha = 0.8 if is_min else 0.5
                    linewidth = 2.5 if is_min else 1.2
                    
                    ax.plot([od_center[1], centroid[1]], [od_center[0], centroid[0]], 
                           color=color, alpha=alpha, linewidth=linewidth, zorder=10 if is_min else 5)
                    
                    # Mark lesion centroid with medical-appropriate color
                    marker_size = 8 if is_min else 5
                    ax.plot(centroid[1], centroid[0], 'o', markersize=marker_size,
                           color='#14B8A6', markeredgecolor='#0D9488', 
                           markeredgewidth=1.5 if is_min else 1, 
                           zorder=15 if is_min else 10)
            
            # Add legend with distance info - medical styling
            ax.text(0.02, 0.98, f'Total Lesions: {num_lesions}\nMean Distance: {measurements["avg_distance_mm"]:.2f}mm\nMin Distance: {measurements["min_distance_mm"]:.2f}mm\nMax Distance: {measurements["max_distance_mm"]:.2f}mm',
                   transform=ax.transAxes, fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.95, edgecolor='#2563EB', linewidth=2),
                   fontweight='600', color='#1E293B')
        else:
            # No lesions detected
            ax.text(0.5, 0.5, 'No lesions detected in this image',
                   transform=ax.transAxes, fontsize=14, verticalalignment='center',
                   horizontalalignment='center',
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8, edgecolor='orange', linewidth=2),
                   fontweight='600')
    else:
        # No optic disc detected
        ax.text(0.5, 0.5, 'No optic disc detected in this image',
               transform=ax.transAxes, fontsize=14, verticalalignment='center',
               horizontalalignment='center',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8, edgecolor='orange', linewidth=2),
               fontweight='600')
    
    # Set title based on what was found
    if num_lesions > 0:
        ax.set_title(f'Spatial Relationships - All {num_lesions} Lesions Connected to Optic Disc', 
                    fontsize=14, fontweight='bold', pad=15)
    else:
        ax.set_title('Spatial Relationships - No Lesions or Optic Disc Detected', 
                    fontsize=14, fontweight='bold', pad=15)
    ax.axis('off')
    
    plt.tight_layout()
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    buf.seek(0)
    plt.close(fig)
    
    return buf


def create_pdf_report(image_path, masks, measurements, viz_buffer, mask_buffer, dist_buffer, filename):
    """
    Create comprehensive professional medical PDF report.
    
    Returns:
    BytesIO object with PDF
    """
    buf = io.BytesIO()
    
    # Define professional medical color scheme
    header_color = '#1a4d7a'  # Deep medical blue
    accent_color = '#16a085'  # Teal accent
    text_dark = '#2c3e50'
    text_medium = '#34495e'
    bg_light = '#ecf0f1'

    original_img = Image.open(image_path).convert('RGB')
    analysis_timestamp = datetime.now().strftime("%B %d, %Y  %H:%M")
    
    def add_section_title(fig, y, title):
        fig.text(0.05, y, title, fontsize=12, fontweight='bold', color=header_color)
        fig.add_artist(Line2D([0.05, 0.95], [y-0.01, y-0.01], transform=fig.transFigure,
                  color=accent_color, linewidth=1.4, alpha=0.6))
        return y - 0.045
    
    with PdfPages(buf) as pdf:
        # ============ PAGE 1: EXECUTIVE SUMMARY ============
        fig = plt.figure(figsize=(8.5, 11), facecolor='white')
        
        # Professional header
        header_ax = fig.add_axes([0, 0.92, 1, 0.08])
        header_ax.set_facecolor(header_color)
        header_ax.text(0.5, 0.6, 'RETINAL LESION EVALUATION REPORT',
              ha='center', va='center', fontsize=20, fontweight='bold',
              color='white', family='sans-serif')
        header_ax.text(0.5, 0.25, 'Comprehensive AI-assisted fundus analysis',
              ha='center', va='center', fontsize=11,
              color='white', style='italic', alpha=0.9)
        header_ax.axis('off')
        
        # Patient/Image information
        fig.text(0.05, 0.87, f'Image ID: {filename}', fontsize=11, color=text_dark)
        fig.text(0.05, 0.845, f'Analysis Date: {analysis_timestamp}', fontsize=9, color=text_medium)
        fig.text(0.55, 0.87, f'Image Resolution: {original_img.size[0]} x {original_img.size[1]} px',
         fontsize=9, color=text_medium)
        fig.text(0.55, 0.845, f'Model: {MODEL_PATH}', fontsize=9, color=text_medium)
        fig.text(0.92, 0.83, 'Page 1 of 4', fontsize=8, color=text_medium, ha='right', style='italic')
        
        # Severity badge
        severity_colors = {
        'minimal': '#27ae60',
        'mild': '#f39c12',
        'moderate': '#e67e22',
        'severe': '#c0392b'
        }
        severity_color = severity_colors.get(measurements['severity'].lower(), '#95a5a6')
        badge = mpatches.FancyBboxPatch((0.55, 0.79), 0.38, 0.045, boxstyle='round,pad=0.015',
                    transform=fig.transFigure, facecolor=severity_color,
                    edgecolor='none')
        fig.patches.append(badge)
        fig.text(0.57, 0.805, f'Severity Classification: {measurements["severity"].upper()}',
         fontsize=11, fontweight='bold', color='white')
        fig.text(0.57, 0.785, measurements['severity_description'], fontsize=9,
         color='white', alpha=0.9)
        
        # Imaging panels
        orig_ax = fig.add_axes([0.05, 0.43, 0.42, 0.35])
        orig_ax.imshow(original_img)
        orig_ax.set_title('Original Fundus Capture', fontsize=11, fontweight='bold')
        orig_ax.axis('off')
        
        viz_buffer.seek(0)
        overlay_img = Image.open(viz_buffer)
        overlay_ax = fig.add_axes([0.53, 0.43, 0.42, 0.35])
        overlay_ax.imshow(overlay_img)
        overlay_ax.set_title('Lesion Detection Overlay', fontsize=11, fontweight='bold')
        overlay_ax.axis('off')
        
        fig.text(0.05, 0.38, 'Key Quantitative Highlights', fontsize=12, fontweight='bold', color=header_color)
        fig.add_artist(Line2D([0.05, 0.95], [0.372, 0.372], transform=fig.transFigure,
                  color=accent_color, linewidth=1.2, alpha=0.5))
        
        summary_cards = [
        ('Total Lesion Area', f"{measurements['total_area_mm2']:.3f} mm²", f"{measurements['total_area_pixels']} pixels"),
        ('Number of Lesion Regions', f"{measurements['num_lesions']}", 'Independent clusters'),
        ('Largest Lesion', f"{measurements['largest_lesion_mm2']:.3f} mm²", f"{measurements['largest_lesion_pixels']} pixels"),
        ('Mean Distance to Optic Disc', f"{measurements['avg_distance_mm']:.2f} mm", f"{measurements['avg_distance_pixels']:.1f} pixels"),
        ('Nearest Lesion to Disc', f"{measurements['min_distance_mm']:.2f} mm", f"{measurements['min_distance_pixels']:.1f} pixels"),
        ('Optic Disc Reference', f"{measurements['optic_disc_diameter_mm']:.1f} mm", f"Scale {measurements['scale_factor']:.4f} mm/px")
        ]
        card_width, card_height = 0.27, 0.08
        positions = [(0.05, 0.28), (0.36, 0.28), (0.67, 0.28),
             (0.05, 0.17), (0.36, 0.17), (0.67, 0.17)]
        for (label, value, subtitle), (x, y) in zip(summary_cards, positions):
            card = mpatches.FancyBboxPatch((x, y), card_width, card_height, transform=fig.transFigure,
                               boxstyle='round,pad=0.02', facecolor='#f5f8fb', edgecolor='#dce4f2')
            fig.patches.append(card)
            fig.text(x + 0.015, y + 0.055, label, fontsize=9.5, fontweight='600', color=text_dark)
            fig.text(x + 0.015, y + 0.03, value, fontsize=12, fontweight='bold', color=accent_color)
            fig.text(x + 0.015, y + 0.012, subtitle, fontsize=8.5, color=text_medium)
        
        # Interpretation summary
        summary_box = mpatches.FancyBboxPatch((0.05, 0.07), 0.9, 0.08, transform=fig.transFigure,
                          boxstyle='round,pad=0.02', facecolor='#fff9e6', edgecolor='#f6d365')
        fig.patches.append(summary_box)
        fig.text(0.06, 0.125, 'Clinical Synopsis:', fontsize=11, fontweight='bold', color=header_color)
        fig.text(0.06, 0.102, measurements['interpretation'], fontsize=9.5, color=text_dark, wrap=True)
        fig.text(0.06, 0.082, f"Recommendation: {measurements['recommendation']}", fontsize=9, color=text_dark)
        
        pdf.savefig(fig, facecolor='white', edgecolor='none')
        plt.close(fig)
        
        # ============ PAGE 2: DETAILED CLINICAL REPORT ============
        fig = plt.figure(figsize=(8.5, 11), facecolor='white')
        header_ax = fig.add_axes([0, 0.92, 1, 0.08])
        header_ax.set_facecolor(header_color)
        header_ax.text(0.5, 0.5, 'QUANTITATIVE FINDINGS & NARRATIVE INTERPRETATION',
              ha='center', va='center', fontsize=15, fontweight='bold', color='white')
        header_ax.axis('off')
        fig.text(0.92, 0.88, 'Page 2 of 4', fontsize=8, color=text_medium, style='italic')
        
        y_pos = 0.86
        y_pos = add_section_title(fig, y_pos, '1. Quantitative Measurements')
        quant_text = [
        f"Total lesion burden: {measurements['total_area_mm2']:.3f} mm² across {measurements['num_lesions']} regions",
        f"Largest lesion spans {measurements['largest_lesion_mm2']:.3f} mm² ({measurements['largest_lesion_pixels']} px)",
        f"Lesion distribution calibrated with optic disc diameter of {measurements['optic_disc_diameter_mm']:.1f} mm",
        f"Image scale factor confirms {measurements['scale_factor']:.4f} mm per pixel"
        ]
        for line in quant_text:
            fig.text(0.07, y_pos, f"• {line}", fontsize=10, color=text_dark)
            y_pos -= 0.03
        
        y_pos -= 0.015
        y_pos = add_section_title(fig, y_pos, '2. Spatial Distribution Relative to Optic Disc')
        spatial_text = [
        f"Mean lesion distance: {measurements['avg_distance_mm']:.2f} mm ({measurements['avg_distance_pixels']:.1f} px)",
        f"Minimum lesion distance: {measurements['min_distance_mm']:.2f} mm ({measurements['min_distance_pixels']:.1f} px)",
        f"Maximum lesion distance: {measurements['max_distance_mm']:.2f} mm ({measurements['max_distance_pixels']:.1f} px)",
        measurements['location_analysis']
        ]
        for idx, line in enumerate(spatial_text):
            prefix = '• ' if idx < 3 else 'Narrative: '
            fig.text(0.07, y_pos, f"{prefix}{line}", fontsize=10, color=text_dark)
            y_pos -= 0.03
        
        y_pos -= 0.01
        y_pos = add_section_title(fig, y_pos, '3. Clinical Interpretation')
        fig.text(0.07, y_pos, measurements['severity_description'], fontsize=10, color=text_dark)
        y_pos -= 0.03
        fig.text(0.07, y_pos, measurements['interpretation'], fontsize=10, color=text_dark, wrap=True)
        y_pos -= 0.05
        
        recommendations = measurements['recommendation'].replace('. ', '.|').split('|')
        fig.text(0.07, y_pos, 'Recommended Actions:', fontsize=10, fontweight='600', color=text_dark)
        y_pos -= 0.03
        for rec in recommendations:
            rec = rec.strip()
            if rec:
                fig.text(0.09, y_pos, f"• {rec}", fontsize=9.5, color=text_dark)
                y_pos -= 0.025
        fig.text(0.09, y_pos, '• Correlate findings with clinical exam and prior imaging where available', fontsize=9.5, color=text_dark)
        y_pos -= 0.025
        fig.text(0.09, y_pos, '• Schedule follow-up evaluation if patient is symptomatic or lesions progress', fontsize=9.5, color=text_dark)
        y_pos -= 0.05
        
        disclaimer_box = mpatches.FancyBboxPatch((0.05, 0.05), 0.9, 0.08, transform=fig.transFigure,
                         boxstyle='round,pad=0.02', facecolor='#fff3cd', edgecolor='#f8d7a6')
        fig.patches.append(disclaimer_box)
        fig.text(0.07, 0.1,
         'DISCLAIMER: Automated AI interpretation. Final diagnosis and management decisions must be rendered by a licensed ophthalmologist.',
         fontsize=8.5, color='#7c5a00', wrap=True)
        fig.text(0.07, 0.08,
         'Please review imaging quality, correlate with patient history, and consider additional diagnostics when indicated.',
         fontsize=8.5, color='#7c5a00', wrap=True)
        
        pdf.savefig(fig, facecolor='white', edgecolor='none')
        plt.close(fig)
        
        # ============ PAGE 3: LESION MASK VISUALIZATION ============
        fig = plt.figure(figsize=(8.5, 11), facecolor='white')
        
        # Header
        header_ax = fig.add_axes([0, 0.92, 1, 0.08])
        header_ax.set_facecolor(header_color)
        header_ax.text(0.5, 0.5, 'BINARY LESION MASK', 
                      ha='center', va='center', fontsize=16, fontweight='bold', 
                      color='white')
        header_ax.axis('off')
        
        # Page info
        fig.text(0.92, 0.88, 'Page 3 of 4', fontsize=8, color=text_medium, style='italic')
        fig.text(0.5, 0.87, 'Segmented lesion regions (white) on black background', 
                ha='center', fontsize=9, color=text_medium, style='italic')
        
        # Mask visualization
        mask_buffer.seek(0)
        img = Image.open(mask_buffer)
        mask_ax = fig.add_axes([0.07, 0.13, 0.86, 0.7])
        mask_ax.imshow(img, interpolation='nearest', aspect='auto')
        mask_ax.set_title(f'Total Lesion Area: {measurements["total_area_mm2"]:.3f} mm² | Regions: {measurements["num_lesions"]}',
                         fontsize=11, fontweight='600', color=text_dark, pad=15)
        mask_ax.axis('off')
        
        # Add border
        rect = plt.Rectangle((0.065, 0.12), 0.87, 0.73, 
                            fill=False, color=accent_color, linewidth=2, 
                            transform=fig.transFigure, clip_on=False)
        fig.patches.append(rect)
        
        pdf.savefig(fig, facecolor='white', edgecolor='none')
        plt.close(fig)
        
        # ============ PAGE 4: SPATIAL DISTANCE ANALYSIS ============
        fig = plt.figure(figsize=(8.5, 11), facecolor='white')
        
        # Header
        header_ax = fig.add_axes([0, 0.92, 1, 0.08])
        header_ax.set_facecolor(header_color)
        header_ax.text(0.5, 0.5, 'SPATIAL DISTANCE ANALYSIS', 
                      ha='center', va='center', fontsize=16, fontweight='bold', 
                      color='white')
        header_ax.axis('off')
        
        # Page info
        fig.text(0.92, 0.88, 'Page 4 of 4', fontsize=8, color=text_medium, style='italic')
        fig.text(0.5, 0.87, 'Distance relationships between lesions and optic disc', 
                ha='center', fontsize=9, color=text_medium, style='italic')
        
        # Distance visualization
        dist_buffer.seek(0)
        img = Image.open(dist_buffer)
        dist_ax = fig.add_axes([0.07, 0.13, 0.86, 0.7])
        dist_ax.imshow(img)
        dist_ax.set_title(f'Mean Distance: {measurements["avg_distance_mm"]:.2f} mm | Min Distance: {measurements["min_distance_mm"]:.2f} mm | Max Distance: {measurements["max_distance_mm"]:.2f} mm',
                         fontsize=10, fontweight='600', color=text_dark, pad=15)
        dist_ax.axis('off')
        
        # Add border
        rect = plt.Rectangle((0.065, 0.12), 0.87, 0.73, 
                            fill=False, color=accent_color, linewidth=2, 
                            transform=fig.transFigure, clip_on=False)
        fig.patches.append(rect)
        
        # Legend explanation
        legend_ax = fig.add_axes([0.1, 0.04, 0.8, 0.06])
        legend_ax.set_facecolor(bg_light)
        legend_ax.text(0.5, 0.65, '🔵 Optic Disc  |  🟢 Lesion Centroids  |  📏 Distance Lines (cyan = minimum distance)', 
                      ha='center', va='center', fontsize=9, color=text_dark, fontweight='500')
        legend_ax.axis('off')
        
        pdf.savefig(fig, facecolor='white', edgecolor='none')
        plt.close(fig)
    
    buf.seek(0)
    return buf


def create_individual_overlays(image_path, masks, original_size):
    """
    Create separate transparent overlay images for each lesion type.
    Each overlay is a transparent PNG with only the colored mask visible.
    
    Returns:
        dict of base64 encoded PNG images for each lesion type
    """
    overlays = {}
    colors = {
        'optic_disc': [255, 223, 0, 180],  # Gold with alpha
        'hard_exudates': [0, 255, 255, 180],  # Cyan
    'soft_exudates': [255, 140, 0, 180],  # Dark Orange
        'haemorrhages': [220, 20, 60, 180],  # Crimson
        'microaneurysms': [255, 0, 255, 180]  # Magenta
    }
    
    lesion_types = ['optic_disc', 'hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']
    
    for lesion_type in lesion_types:
        # Resize mask to original size
        mask = Image.fromarray((masks[lesion_type] * 255).astype(np.uint8))
        mask_resized = mask.resize(original_size, Image.NEAREST)
        mask_array = np.array(mask_resized) > 0
        
        # Create RGBA image (transparent background)
        h, w = original_size[1], original_size[0]
        overlay_rgba = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Apply color only where mask is true
        color = colors[lesion_type]
        overlay_rgba[mask_array] = color
        
        # Convert to PIL Image
        overlay_pil = Image.fromarray(overlay_rgba, 'RGBA')
        
        # Save to BytesIO and convert to base64
        buf = io.BytesIO()
        overlay_pil.save(buf, format='PNG')
        buf.seek(0)
        
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')
        overlays[lesion_type] = img_base64
    
    return overlays


def create_individual_masks(masks, original_size):
    """Create separate binary mask PNGs for each lesion type (black background, white lesion)."""
    mask_images = {}
    lesion_types = ['optic_disc', 'hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']

    for lesion_type in lesion_types:
        # Create an RGBA image where the lesion area is white and background is transparent
        mask = Image.fromarray((masks[lesion_type] * 255).astype(np.uint8)).convert('L')
        mask_resized = mask.resize(original_size, Image.NEAREST)

        # Create a white image and use the mask as its alpha channel
        white_img = Image.new('RGBA', original_size, (255, 255, 255, 0))
        # The resized mask acts as alpha: 255 where lesion exists, 0 elsewhere
        white_img.putalpha(mask_resized)

        buf = io.BytesIO()
        white_img.save(buf, format='PNG')
        buf.seek(0)

        mask_images[lesion_type] = base64.b64encode(buf.read()).decode('utf-8')

    return mask_images


def quantify_5channel_lesions(masks, original_size):
    """
    Calculate measurements for all 5 lesion types with fovea-based distance zones.
    
    Returns:
        dict with measurements for each lesion type including distance zones
    """
    from scipy import ndimage
    
    # Get optic disc properties for scale
    od_mask = masks['optic_disc']
    od_pixels = np.sum(od_mask > 0)
    od_diameter_px = 2 * np.sqrt(od_pixels / np.pi) if od_pixels > 0 else 100
    od_radius_px = od_diameter_px / 2
    scale_factor = 1.8 / od_diameter_px if od_diameter_px > 0 else 0.0036
    
    # Find OD center
    if np.sum(od_mask) > 0:
        od_coords = np.argwhere(od_mask > 0)
        od_center = od_coords.mean(axis=0).astype(int)
        od_center_xy = (int(od_center[1]), int(od_center[0]))  # (x, y) format
    else:
        od_center = np.array([256, 256])  # Default center
        od_center_xy = (256, 256)
    
    # Masks are in the frame returned by segment_image (original image frame since the shared pipeline; 512x512 for the legacy fallback),
    # so derive the frame size from the mask instead of assuming 512.
    mask_h, mask_w = od_mask.shape[:2]
    risk_zone_data = calculate_fovea_risk_zones(masks, od_center_xy, od_radius_px, mask_w)
    
    # Scale OD center and fovea center to original image size
    scale_y = original_size[1] / mask_h
    scale_x = original_size[0] / mask_w
    od_center_original_x = int(od_center[1] * scale_x)
    od_center_original_y = int(od_center[0] * scale_y)
    
    # Scale fovea center to original size
    fovea_original_x = int(risk_zone_data['fovea_center']['x'] * scale_x)
    fovea_original_y = int(risk_zone_data['fovea_center']['y'] * scale_y)
    
    service_quant_result = quant_engine.quantify_lesions(
        image_id="uploaded_image",
        optic_disc_mask=masks['optic_disc'],
        hard_exudates_mask=masks['hard_exudates'],
        soft_exudates_mask=masks['soft_exudates'],
        haemorrhages_mask=masks['haemorrhages'],
        microaneurysms_mask=masks['microaneurysms'],
    )

    results = {
        'optic_disc': {
            'diameter_mm': 1.8,
            'diameter_px': float(od_diameter_px),
            'area_mm2': float(od_pixels * scale_factor ** 2),
            'center': [int(od_center[1]), int(od_center[0])]  # [x, y]
        },
        'optic_disc_center': {
            'x': od_center_original_x,
            'y': od_center_original_y
        },
        'scale_factor': float(scale_factor),
        'fovea_analysis': {
            'fovea_center': {'x': fovea_original_x, 'y': fovea_original_y},
            'fovea_center_512': risk_zone_data['fovea_center'],  # in the mask frame (name kept for compatibility)
            'eye_laterality': risk_zone_data['eye_laterality'],
            'optic_disc_radius': float(od_radius_px * max(scale_x, scale_y)),  # Scaled radius
            'disc_diameter_px': float(od_diameter_px * max(scale_x, scale_y)),  # Scaled diameter
            'lesions': risk_zone_data['lesions']
        },
        'lesions': {}
    }

    results['service_quantification'] = {
        'disc_diameter_px': float(service_quant_result['disc_info']['diameter_px']),
        'scale_mm_per_px': float(service_quant_result['disc_info']['scale_mm_per_px']),
        'lesion_keys': list(service_quant_result.get('lesions', {}).keys()),
    }
    
    lesion_types = ['hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']
    
    for lesion_type in lesion_types:
        mask = masks[lesion_type]
        
        # Count regions
        labeled, num_regions = ndimage.label(mask)
        total_pixels = np.sum(mask > 0)
        total_area_mm2 = total_pixels * (scale_factor ** 2)
        
        # Get distance-zone info for this lesion type (fovea-based)
        risk_info = risk_zone_data['lesions'].get(lesion_type, {})
        
        results['lesions'][lesion_type] = {
            'count': int(num_regions),
            'total_area_mm2': float(total_area_mm2),
            'total_pixels': int(total_pixels),
            'risk_zones': risk_info.get('zone_distribution', {}),
            'closest_to_fovea_dd': risk_info.get('closest_distance_dd', 0),
            'overall_risk': risk_info.get('overall_risk', {'zone': 'N/A', 'risk': 'No data'})
        }
    
    return results


@app.route('/')
def index():
    """Render main page."""
    return render_template(
        'index.html',
        system_name='Diabetic Retinopathy Lesion Segmentation & Quantification System',
        last_update=datetime.now().strftime('%Y-%m-%d'),
        asset_version=datetime.now().strftime('%Y%m%d%H%M%S')
    )


@app.route('/api/train/request', methods=['POST'])
def create_train_request():
    """Create backend-consumable train/validation request and generated config files."""
    try:
        payload = request.get_json(silent=True) or {}
        record = _create_training_request_artifacts(payload)
        return jsonify({'success': True, 'request': record})
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        print(f"Train request creation failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Train request failed: {str(e)}'}), 500


@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze uploaded image with 5-channel lesion detection."""
    filepath = None
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Please upload an image file.'}), 400
        
        # Use an OS temporary file and remove it after the request.
        filename = secure_filename(file.filename)
        with tempfile.NamedTemporaryFile(prefix='idrid_', suffix=Path(filename).suffix, delete=False) as temporary_file:
            filepath = temporary_file.name
        file.save(filepath)
        
        # Run 5-channel segmentation
        masks, original_size = segment_image(filepath)
        
        # Get comprehensive measurements
        measurements = quantify_5channel_lesions(masks, original_size)
        
        # Create individual overlays for each lesion type
        overlays = create_individual_overlays(filepath, masks, original_size)
        mask_images = create_individual_masks(masks, original_size)
        
        # Save original image as base64
        with open(filepath, 'rb') as f:
            original_base64 = base64.b64encode(f.read()).decode('utf-8')

        os.remove(filepath)
        filepath = None
        
        # Return results
        return jsonify({
            'success': True,
            'measurements': measurements,
            'overlays': overlays,
            'mask_images': mask_images,
            'inference_profile': get_active_inference_profile(),
            'original_image': original_base64,
            'filename': filename,
            'image_size': f"{original_size[0]}x{original_size[1]}",
            'device': str(device)
        })
    
    except Exception as e:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        print(f"Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500


def _decode_base64_image(image_b64, mode='RGB'):
    img_bytes = base64.b64decode(image_b64)
    pil_img = Image.open(io.BytesIO(img_bytes))
    return pil_img.convert(mode)


def _compose_overlay_image(original_b64, overlays_dict):
    base = _decode_base64_image(original_b64, mode='RGBA')
    lesion_order = ['optic_disc', 'hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']

    for lesion in lesion_order:
        overlay_b64 = overlays_dict.get(lesion)
        if not overlay_b64:
            continue
        overlay = _decode_base64_image(overlay_b64, mode='RGBA').resize(base.size, Image.NEAREST)
        base = Image.alpha_composite(base, overlay)

    return base.convert('RGB')


@app.route('/generate-clinical-pdf', methods=['POST'])
def generate_clinical_pdf():
    """Generate clinical print PDF with image overlays and patient/doctor metadata."""
    try:
        data = request.get_json() or {}

        filename = data.get('filename', 'unknown')
        image_size = data.get('image_size', 'N/A')
        measurements = data.get('measurements', {})
        patient_name = data.get('patient_name', 'Unknown')
        patient_id = data.get('patient_id', 'N/A')
        patient_age = data.get('patient_age', 'N/A')
        patient_sex = data.get('patient_sex', 'N/A')
        doctor_name = data.get('doctor_name', 'Unknown')
        exam_date = data.get('exam_date', datetime.now().strftime('%Y-%m-%d'))
        original_b64 = data.get('original_image')
        overlays = data.get('overlays', {}) or {}

        if not original_b64:
            return jsonify({'error': 'Missing original_image in request'}), 400

        original_img = _decode_base64_image(original_b64, mode='RGB')
        overlay_img = _compose_overlay_image(original_b64, overlays)

        lesion_rows = []
        lesion_map = [
            ('hard_exudates', 'Hard Exudates'),
            ('soft_exudates', 'Soft Exudates'),
            ('haemorrhages', 'Haemorrhages'),
            ('microaneurysms', 'Microaneurysms')
        ]
        for key, label in lesion_map:
            d = measurements.get('lesions', {}).get(key, {})
            lesion_rows.append([
                label,
                int(d.get('count', 0)),
                f"{float(d.get('total_area_mm2', 0.0)):.3f}",
                d.get('overall_risk', {}).get('risk', 'N/A')
            ])

        buf = io.BytesIO()
        with PdfPages(buf) as pdf:
            fig = plt.figure(figsize=(8.5, 11), facecolor='white')

            # Header
            fig.text(0.5, 0.97, 'Clinical Retinal Lesion Report', ha='center', va='top', fontsize=18, fontweight='bold')
            fig.text(0.5, 0.945, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}', ha='center', va='top', fontsize=9, color='#475467')

            # Patient/doctor block
            info_lines = [
                f'Patient: {patient_name}',
                f'Patient ID: {patient_id}',
                f'Age/Sex: {patient_age} / {patient_sex}',
                f'Doctor: {doctor_name}',
                f'Exam Date: {exam_date}',
                f'Image: {filename} ({image_size})'
            ]
            fig.text(0.05, 0.90, '\n'.join(info_lines), fontsize=10, va='top')

            # Images
            ax1 = fig.add_axes([0.05, 0.44, 0.42, 0.36])
            ax1.imshow(original_img)
            ax1.set_title('Original Image', fontsize=11)
            ax1.axis('off')

            ax2 = fig.add_axes([0.53, 0.44, 0.42, 0.36])
            ax2.imshow(overlay_img)
            ax2.set_title('Original + All Overlays', fontsize=11)
            ax2.axis('off')

            # Lesion summary table
            ax_table = fig.add_axes([0.05, 0.10, 0.9, 0.25])
            ax_table.axis('off')
            table = ax_table.table(
                cellText=lesion_rows,
                colLabels=['Lesion', 'Count', 'Area (mm2)', 'Zone'],
                loc='center'
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 1.5)

            fig.text(0.05, 0.06, 'Note: AI-assisted report. Final diagnosis must be confirmed by a licensed ophthalmologist.', fontsize=8, color='#667085')

            pdf.savefig(fig, facecolor='white', edgecolor='none')
            plt.close(fig)

        buf.seek(0)
        return send_file(
            buf,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'clinical_print_{filename.replace(".", "_")}.pdf'
        )
    except Exception as e:
        print(f"Error generating clinical print PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Clinical PDF generation failed: {str(e)}'}), 500


@app.route('/generate-pdf', methods=['POST'])
def generate_pdf():
    """Generate a research PDF report with fovea-based distance-zone analysis."""
    try:
        data = request.get_json()
        filename = data.get('filename', 'unknown')
        measurements = data.get('measurements', {})
        image_size = data.get('image_size', 'N/A')
        
        # Create PDF
        buf = io.BytesIO()
        analysis_timestamp = datetime.now().strftime("%B %d, %Y  %H:%M")
        
        # Define professional medical color scheme
        header_color = '#1a4d7a'
        accent_color = '#16a085'
        text_dark = '#2c3e50'
        text_medium = '#34495e'
        
        # Distance zone colors
        risk_colors = {
            'Zone 1': '#ef4444',
            'Zone 2': '#f97316',
            'Zone 3': '#eab308',
            'Zone 4': '#22c55e'
        }
        
        with PdfPages(buf) as pdf:
            # ============ PAGE 1: EXECUTIVE SUMMARY ============
            fig = plt.figure(figsize=(8.5, 11), facecolor='white')
            
            # Professional header
            header_ax = fig.add_axes([0, 0.92, 1, 0.08])
            header_ax.set_facecolor(header_color)
            header_ax.text(0.5, 0.6, 'RETINAL LESION EVALUATION REPORT',
                  ha='center', va='center', fontsize=20, fontweight='bold',
                  color='white', family='sans-serif')
            header_ax.text(0.5, 0.25, 'Fovea-Based Distance Zone Analysis',
                  ha='center', va='center', fontsize=11,
                  color='white', style='italic', alpha=0.9)
            header_ax.axis('off')
            
            # Image/Analysis information
            fig.text(0.05, 0.87, f'Image: {filename}', fontsize=11, color=text_dark, fontweight='bold')
            fig.text(0.05, 0.845, f'Analysis Date: {analysis_timestamp}', fontsize=9, color=text_medium)
            fig.text(0.05, 0.82, f'Image Size: {image_size}', fontsize=9, color=text_medium)
            
            # Eye laterality badge
            fovea_analysis = measurements.get('fovea_analysis', {})
            eye_laterality = fovea_analysis.get('eye_laterality', 'N/A')
            eye_label = 'Left Eye (OS)' if eye_laterality == 'OS' else 'Right Eye (OD)' if eye_laterality == 'OD' else 'Unknown'
            
            badge = mpatches.FancyBboxPatch((0.55, 0.85), 0.38, 0.04, boxstyle='round,pad=0.015',
                        transform=fig.transFigure, facecolor=accent_color, edgecolor='none')
            fig.patches.append(badge)
            fig.text(0.74, 0.865, f'👁 {eye_label}', ha='center', va='center',
                 fontsize=12, fontweight='bold', color='white')
            
            # Section: Fovea Analysis
            y_pos = 0.78
            fig.text(0.05, y_pos, '📍 Fovea Estimation', fontsize=14, fontweight='bold', color=header_color)
            fig.add_artist(Line2D([0.05, 0.95], [y_pos-0.015, y_pos-0.015], transform=fig.transFigure,
                      color=accent_color, linewidth=1.5, alpha=0.6))
            
            fovea_center = fovea_analysis.get('fovea_center', {})
            od_center = measurements.get('optic_disc_center', {})
            disc_diameter = fovea_analysis.get('disc_diameter_px', 0)
            
            y_pos -= 0.05
            fig.text(0.07, y_pos, f'• Optic Disc Center: ({od_center.get("x", 0)}, {od_center.get("y", 0)}) px', fontsize=10, color=text_dark)
            y_pos -= 0.025
            fig.text(0.07, y_pos, f'• Estimated Fovea Center: ({fovea_center.get("x", 0)}, {fovea_center.get("y", 0)}) px', fontsize=10, color=text_dark)
            y_pos -= 0.025
            fig.text(0.07, y_pos, f'• Disc Diameter: {disc_diameter:.1f} px (Reference: 1.8 mm)', fontsize=10, color=text_dark)
            
            # Section: Distance Zone Summary
            y_pos -= 0.05
            fig.text(0.05, y_pos, '🎯 Distance Zone Summary by Lesion Type', fontsize=14, fontweight='bold', color=header_color)
            fig.add_artist(Line2D([0.05, 0.95], [y_pos-0.015, y_pos-0.015], transform=fig.transFigure,
                      color=accent_color, linewidth=1.5, alpha=0.6))
            
            lesion_types = ['hard_exudates', 'soft_exudates', 'haemorrhages', 'microaneurysms']
            lesion_names = {
                'hard_exudates': 'Hard Exudates',
                'soft_exudates': 'Soft Exudates (Cotton Wool)',
                'haemorrhages': 'Haemorrhages',
                'microaneurysms': 'Microaneurysms'
            }
            
            y_pos -= 0.04
            for lesion_type in lesion_types:
                lesion_data = measurements.get('lesions', {}).get(lesion_type, {})
                count = lesion_data.get('count', 0)
                area = lesion_data.get('total_area_mm2', 0)
                closest_dd = lesion_data.get('closest_to_fovea_dd', 0)
                overall_risk = lesion_data.get('overall_risk', {})
                risk_level = overall_risk.get('zone', 'N/A')
                
                risk_color = risk_colors.get(risk_level, '#64748b')
                
                # Lesion type header
                fig.text(0.07, y_pos, f'▪ {lesion_names.get(lesion_type, lesion_type)}:', 
                        fontsize=11, fontweight='bold', color=text_dark)
                
                # Risk badge
                if count > 0:
                    badge = mpatches.FancyBboxPatch((0.55, y_pos-0.008), 0.38, 0.025, boxstyle='round,pad=0.01',
                                transform=fig.transFigure, facecolor=risk_color, edgecolor='none', alpha=0.9)
                    fig.patches.append(badge)
                    fig.text(0.74, y_pos + 0.003, f'{risk_level}', ha='center', va='center',
                         fontsize=9, fontweight='bold', color='white')
                
                y_pos -= 0.025
                fig.text(0.10, y_pos, f'Count: {count}  |  Area: {area:.3f} mm²  |  Closest to Fovea: {closest_dd:.2f} DD' if count > 0 else 'No lesions detected',
                        fontsize=9, color=text_medium)
                
                # Risk zone distribution
                if count > 0:
                    risk_zones = lesion_data.get('risk_zones', {})
                    zone_1 = risk_zones.get('zone_1', {}).get('count', 0)
                    zone_2 = risk_zones.get('zone_2', {}).get('count', 0)
                    zone_3 = risk_zones.get('zone_3', {}).get('count', 0)
                    zone_4 = risk_zones.get('zone_4', {}).get('count', 0)
                    
                    y_pos -= 0.02
                    fig.text(0.10, y_pos, f'Zone Distribution: Zone 1: {zone_1}  |  Zone 2: {zone_2}  |  Zone 3: {zone_3}  |  Zone 4: {zone_4}',
                            fontsize=8, color=text_medium)
                
                y_pos -= 0.04
            
            # Section: Clinical Notes
            y_pos -= 0.02
            fig.text(0.05, y_pos, '📋 Distance Zone Reference', fontsize=14, fontweight='bold', color=header_color)
            fig.add_artist(Line2D([0.05, 0.95], [y_pos-0.015, y_pos-0.015], transform=fig.transFigure,
                      color=accent_color, linewidth=1.5, alpha=0.6))
            
            y_pos -= 0.04
            zones_info = [
                ('Zone 1 (≤1 DD)', 'Distance from fovea is at most 1 DD', '#ef4444'),
                ('Zone 2 (>1–2 DD)', 'Distance from fovea is greater than 1 DD and at most 2 DD', '#f97316'),
                ('Zone 3 (>2–3 DD)', 'Distance from fovea is greater than 2 DD and at most 3 DD', '#eab308'),
                ('Zone 4 (>3 DD)', 'Distance from fovea is greater than 3 DD', '#22c55e')
            ]
            
            for zone, desc, color in zones_info:
                fig.text(0.07, y_pos, zone, fontsize=10, fontweight='bold', color=color)
                fig.text(0.32, y_pos, desc, fontsize=9, color=text_medium)
                y_pos -= 0.025
            
            # Footer
            fig.text(0.5, 0.02, 'Generated by AI-Powered Retinal Lesion Analysis System', 
                    ha='center', fontsize=8, color=text_medium, style='italic')
            fig.text(0.95, 0.02, 'Page 1 of 1', ha='right', fontsize=8, color=text_medium)
            
            pdf.savefig(fig, facecolor='white', edgecolor='none')
            plt.close(fig)
        
        buf.seek(0)
        
        return send_file(
            buf,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'retinal_analysis_{filename.replace(".", "_")}.pdf'
        )
    
    except Exception as e:
        print(f"Error generating PDF: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'PDF generation failed: {str(e)}'}), 500


@app.route('/download/<filename>')
def download(filename):
    """Download result file."""
    filepath = os.path.join(app.config['RESULTS_FOLDER'], filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404


@app.route('/download-pdf/<pdf_filename>')
def download_pdf(pdf_filename):
    """Download PDF report."""
    filepath = os.path.join(app.config['RESULTS_FOLDER'], pdf_filename)
    if os.path.exists(filepath):
        return send_file(filepath, 
                        mimetype='application/pdf',
                        as_attachment=True,
                        download_name=pdf_filename)
    return jsonify({'error': 'PDF not found'}), 404


if __name__ == '__main__':
    print("=" * 60)
    print("Retinal Lesion Analysis Web Interface")
    print("=" * 60)
    print(f"Production ensemble config: {PRODUCTION_ENSEMBLE_PATH}")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print("\nStarting server...")
    print("Open your browser and navigate to: http://127.0.0.1:5050")
    print("=" * 60)
    
    app.run(debug=False, host='127.0.0.1', port=5050)
