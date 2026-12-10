"""
Run one-call production ensemble inference for all lesion masks.

This script composes specialist binary DeepLabV3+ models with a multi-channel
fallback model and returns all five masks in one run.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Add project root to import path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

from src.models import create_unet
from src.models.multihead_unet import MultiHeadUNet
from src.models.smp_multihead import SMPMultiHead
from src.preprocessing.clahe import CLAHEPreprocessor

CHANNELS = [
    "optic_disc",
    "hard_exudates",
    "soft_exudates",
    "haemorrhages",
    "microaneurysms",
]


class LoadedModel:
    def __init__(self, model, kind, num_channels, threshold, use_clahe_preprocessing, input_size=512):
        self.model = model
        self.input_size = int(input_size)  # direct-inference resolution validated for this lesion (MA/HE: 640)
        self.kind = kind
        self.num_channels = num_channels
        self.threshold = threshold
        self.use_clahe_preprocessing = use_clahe_preprocessing


def _extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict):
        if "model" in checkpoint_obj and isinstance(checkpoint_obj["model"], dict):
            return checkpoint_obj["model"]
        return checkpoint_obj.get("model_state_dict", checkpoint_obj.get("state_dict", checkpoint_obj))
    return checkpoint_obj


def _normalize_state_dict_candidates(state_dict):
    """Return candidate state_dicts with common training prefixes stripped."""
    if not isinstance(state_dict, dict):
        return [state_dict]

    tensor_items = {k: v for k, v in state_dict.items() if hasattr(v, "shape")}
    if not tensor_items:
        tensor_items = state_dict

    candidates = [tensor_items]
    prefixes = ("model.", "module.", "module.model.", "net.")

    for prefix in prefixes:
        stripped = {
            (k[len(prefix):] if isinstance(k, str) and k.startswith(prefix) else k): v
            for k, v in tensor_items.items()
        }
        if stripped != tensor_items:
            candidates.append(stripped)

    unique = []
    seen = set()
    for cand in candidates:
        sig = tuple(sorted(str(k) for k in cand.keys()))
        if sig not in seen:
            seen.add(sig)
            unique.append(cand)
    return unique


def _best_matching_state_dict_for_model(model_obj, state_dict):
    """Pick the candidate state_dict with the best overlap against model keys."""
    model_keys = set(model_obj.state_dict().keys())
    best = None
    best_overlap = -1

    for cand in _normalize_state_dict_candidates(state_dict):
        overlap = len(model_keys.intersection(cand.keys()))
        if overlap > best_overlap:
            best_overlap = overlap
            best = cand

    return state_dict if best is None else best


def _infer_num_classes_from_state_dict(state_dict, default_classes=5):
    seg_head_keys = [
        "model.segmentation_head.2.weight",
        "segmentation_head.2.weight",
        "model.segmentation_head.0.weight",
        "segmentation_head.0.weight",
        "model.segmentation_head.weight",
        "segmentation_head.weight",
    ]
    for key in seg_head_keys:
        weight = state_dict.get(key)
        if hasattr(weight, "shape") and len(weight.shape) >= 1:
            return int(weight.shape[0])
    return int(default_classes)


def _infer_lesion_refiner_hidden_from_state_dict(state_dict, default_hidden=16):
    hidden_keys = [
        "refiners.0.0.weight",
        "model.refiners.0.0.weight",
        "module.refiners.0.0.weight",
        "module.model.refiners.0.0.weight",
    ]
    for key in hidden_keys:
        weight = state_dict.get(key)
        if hasattr(weight, "shape") and len(weight.shape) >= 1:
            return int(weight.shape[0])
    return int(default_hidden)


def _infer_efficientnet_encoder(state_dict, default_name="efficientnet-b3"):
    stem_key = "model.encoder._conv_stem.weight"
    if stem_key not in state_dict:
        return default_name
    out_channels = int(state_dict[stem_key].shape[0])
    if out_channels == 40:
        return "efficientnet-b3"
    if out_channels == 48:
        return "efficientnet-b4"
    return default_name


def _detect_architecture(state_dict, architecture_hint):
    keys = list(state_dict.keys())

    # Prefer key-based detection first to avoid wrong explicit hints in config.
    # Lesion-aware checkpoints include refiner heads plus wrapped SMP model keys.
    if any(k.startswith("refiners.") for k in keys):
        return "smp_unetpp_lesion_aware"

    if isinstance(architecture_hint, str) and architecture_hint.lower() in {
        "multihead",
        "deeplabv3plus_binary",
        "smp_unetpp",
        "smp_unetpp_lesion_aware",
        "unet",
        "auto",
    }:
        if architecture_hint.lower() != "auto":
            return architecture_hint.lower()

    if any(k.startswith("decoders.") for k in keys):
        return "multihead"
    if any("model.decoder.aspp" in k for k in keys):
        return "deeplabv3plus_binary"
    if any("model.decoder.blocks.x_0_0" in k for k in keys):
        return "smp_unetpp"
    return "unet"


def _load_single_model(model_cfg, default_threshold, device):
    ckpt_path = Path(model_cfg["checkpoint_path"])
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Download the released weights with: python scripts/download_weights.py")

    checkpoint = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state_dict = _extract_state_dict(checkpoint)

    # Preferred path: rebuild EXACTLY the architecture recorded in the checkpoint (lesion_aware / lesion_attention incl.
    # attention and presence heads) and load strictly. The key-based fallbacks below silently dropped the HE/SE
    # attention + presence heads (strict=False), which changed their predictions.
    model_block = checkpoint.get("config", {}).get("model") if isinstance(checkpoint, dict) else None
    if isinstance(model_block, dict) and model_block.get("architecture"):
        model = SMPMultiHead(
            architecture=model_block.get("architecture", "UnetPlusPlus"),
            encoder_name=model_block.get("encoder_name", "efficientnet-b4"),
            encoder_weights=None,
            in_channels=int(model_block.get("in_channels", 3)),
            num_classes=int(model_block.get("out_channels", 1)),
            mode=model_block.get("mode", "shared"),
            decoder_attention_type=model_block.get("decoder_attention_type"),
            lesion_refiner_hidden=int(model_block.get("lesion_refiner_hidden", 16)),
            lesion_refiner_residual=bool(model_block.get("lesion_refiner_residual", True)),
            attention_hidden=int(model_block.get("attention_hidden", 16)),
            enable_presence_head=bool(model_block.get("enable_presence_head", False)),
            presence_head_hidden=int(model_block.get("presence_head_hidden", 32)),
            enable_dffr_fusion=bool(model_block.get("enable_dffr_fusion", False)),
            dffr_hidden=int(model_block.get("dffr_hidden", 32)),
            dffr_blocks=int(model_block.get("dffr_blocks", 2)),
        )
        cleaned = {k.removeprefix("module."): v for k, v in state_dict.items()}
        model.load_state_dict(cleaned, strict=True)
        model.to(device)
        model.eval()
        return LoadedModel(
            model=model,
            kind="smp_multihead_from_checkpoint_config",
            num_channels=int(model_block.get("out_channels", 1)),
            threshold=float(model_cfg.get("threshold", default_threshold)),
            use_clahe_preprocessing=bool(model_cfg.get("use_clahe_preprocessing", False)),
            input_size=int(model_cfg.get("input_size", 512)),
        )

    arch = _detect_architecture(state_dict, model_cfg.get("architecture", "auto"))

    state_dict_to_load = state_dict
    if arch == "deeplabv3plus_binary":
        from src.models.deeplabv3plus_binary import DeepLabV3PlusBinary

        encoder_name = _infer_efficientnet_encoder(state_dict, default_name="efficientnet-b3")
        model = DeepLabV3PlusBinary(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None,
        )
        num_channels = 1
        state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict)
    elif arch == "smp_unetpp_lesion_aware":
        classes = _infer_num_classes_from_state_dict(state_dict, default_classes=5)
        lesion_refiner_hidden = _infer_lesion_refiner_hidden_from_state_dict(state_dict, default_hidden=16)
        model = SMPMultiHead(
            architecture="UnetPlusPlus",
            encoder_name="efficientnet-b4",
            encoder_weights="imagenet",
            in_channels=3,
            num_classes=classes,
            mode="lesion_aware",
            decoder_attention_type="scse",
            lesion_refiner_hidden=lesion_refiner_hidden,
        )
        num_channels = classes
        state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict)
    elif arch == "smp_unetpp":
        import segmentation_models_pytorch as smp

        encoder_name = _infer_efficientnet_encoder(state_dict, default_name="efficientnet-b4")
        classes = _infer_num_classes_from_state_dict(state_dict, default_classes=5)
        model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=classes,
            activation=None,
            decoder_attention_type="scse",
        )
        num_channels = classes
        state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict)
    elif arch == "multihead":
        model = MultiHeadUNet(in_channels=3, encoder_name="efficientnet_b3", pretrained=False)
        num_channels = 5
        state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict)
    else:
        if "outc.conv.weight" in state_dict:
            out_channels = int(state_dict["outc.conv.weight"].shape[0])
        else:
            out_channels = 5
        model = create_unet(in_channels=3, out_channels=out_channels)
        num_channels = out_channels
        state_dict_to_load = _best_matching_state_dict_for_model(model, state_dict)

    try:
        model.load_state_dict(state_dict_to_load, strict=True)
    except RuntimeError:
        model.load_state_dict(state_dict_to_load, strict=False)
    model.to(device)
    model.eval()

    threshold = float(model_cfg.get("threshold", default_threshold))
    use_clahe_preprocessing = bool(model_cfg.get("use_clahe_preprocessing", False))
    return LoadedModel(
        model=model,
        kind=arch,
        num_channels=num_channels,
        threshold=threshold,
        use_clahe_preprocessing=use_clahe_preprocessing,
    )


def _preprocess(image, model_kind, device):
    img_arr = np.array(image)
    tensor = None

    if model_kind == "deeplabv3plus_binary":
        preprocessor = CLAHEPreprocessor(target_size=512)
        processed = preprocessor.process(
            img_arr,
            apply_crop=True,
            apply_clahe=True,
            normalize=True,
        )
        tensor = torch.from_numpy(processed).permute(2, 0, 1).float()
    else:
        img = image.resize((512, 512), Image.BILINEAR)
        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

    if model_kind == "deeplabv3plus_binary":
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std
    return tensor.unsqueeze(0).to(device)


def _fundus_mask(rgb):
    """Retinal field-of-view mask (gray > 12, closed, largest component, filled) - same as evaluation."""
    import cv2
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    b = cv2.morphologyEx((g > 12).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return np.ones(b.shape, bool)
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnt, -1, 1, -1)
    return cv2.erode(out, np.ones((9, 9), np.uint8)).astype(bool)


def _predict_probs(loaded_model, image, device):
    """ONE pipeline for calibration, evaluation and production: ROI crop -> green-channel CLAHE -> SxS resize (S=512; 640 for MA/HE) ->
    ImageNet normalisation -> sigmoid -> resize back -> restore to the original frame -> zero outside the fundus.
    Returns (C, H, W) probabilities in the ORIGINAL image frame."""
    import cv2
    rgb = np.array(image.convert("RGB"))
    h0, w0 = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    contours, _ = cv2.findContours((gray > 12).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea)) if contours else (0, 0, w0, h0)
    roi = rgb[y:y + h, x:x + w].copy()
    roi[:, :, 1] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(roi[:, :, 1])
    S = int(getattr(loaded_model, "input_size", 512))
    t = cv2.resize(roi, (S, S), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    t = (t - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x_t = torch.from_numpy(t.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        y_t = loaded_model.model(x_t)
        if isinstance(y_t, tuple):
            y_t = y_t[0]
        probs = torch.sigmoid(y_t)[0].cpu().numpy()
    fm = _fundus_mask(rgb)
    out = np.zeros((probs.shape[0], h0, w0), np.float32)
    for c in range(probs.shape[0]):
        out[c, y:y + h, x:x + w] = cv2.resize(probs[c], (w, h), interpolation=cv2.INTER_LINEAR)
        out[c][~fm] = 0.0
    return out


def run_inference(image_path, ensemble_config_path, out_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(ensemble_config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    default_threshold = float(cfg.get("default_threshold", 0.5))
    models_cfg = cfg["models"]
    channel_policy = cfg["channel_policy"]

    loaded = {}
    for name, model_cfg in models_cfg.items():
        loaded[name] = _load_single_model(model_cfg, default_threshold, device)
        print(f"Loaded {name}: kind={loaded[name].kind}, channels={loaded[name].num_channels}")

    image = Image.open(image_path).convert("RGB")
    base_name = Path(image_path).stem
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    probs_cache = {}
    for name, mdl in loaded.items():
        probs_cache[name] = _predict_probs(mdl, image, device)

    masks = {}
    for idx, channel_name in enumerate(CHANNELS):
        source = channel_policy[channel_name]
        mdl = loaded[source]
        probs = probs_cache[source]

        if probs.shape[0] == 1:
            channel_prob = probs[0]
        else:
            channel_prob = probs[idx]

        thr = float(cfg.get("threshold_by_channel", {}).get(channel_name, mdl.threshold))  # validation-calibrated, direct-512 mode
        mask = (channel_prob >= thr).astype(np.uint8) * 255
        masks[channel_name] = mask

        Image.fromarray(mask).save(out_path / f"{base_name}_{channel_name}.png")

    stacked = np.stack([masks[c] for c in CHANNELS], axis=0)
    np.save(out_path / f"{base_name}_stacked_masks.npy", stacked)

    summary = {
        "image": str(image_path),
        "ensemble_config": str(ensemble_config_path),
        "outputs": {k: str(out_path / f"{base_name}_{k}.png") for k in CHANNELS},
        "stacked_npy": str(out_path / f"{base_name}_stacked_masks.npy"),
    }
    with open(out_path / f"{base_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="One-call production ensemble inference")
    parser.add_argument("--image", type=str, required=True, help="Input retinal image path")
    parser.add_argument(
        "--ensemble_config",
        type=str,
        default="checkpoints/production_ensemble.json",
        help="Path to production ensemble config",
    )
    parser.add_argument("--out_dir", type=str, default="results/production_ensemble", help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    ensemble_path = Path(args.ensemble_config)
    if not ensemble_path.is_absolute():
        ensemble_path = PROJECT_ROOT / ensemble_path

    result = run_inference(args.image, ensemble_path, args.out_dir)
    print("Saved outputs:")
    for k, v in result["outputs"].items():
        print(f"  {k}: {v}")
    print(f"  stacked: {result['stacked_npy']}")


if __name__ == "__main__":
    main()
