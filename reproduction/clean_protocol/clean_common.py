"""Clean-protocol helpers. Train ONLY on the 43 official-training images of the seed-42 split; validate on the 11; never open the test folder."""
import sys, json, hashlib
from pathlib import Path
import numpy as np, cv2, torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "evaluation")); sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "evaluation"))
import common as C
from src.models.smp_multihead import SMPMultiHead
from src.training.losses import LesionAwareCombinedLoss, DiceLoss
from src.training.augmentation_v2 import get_training_augmentation
CP = R / "reproduction" / "clean_protocol"
EMB = json.load(open(Path(__file__).resolve().parent / "recipe/checkpoint_embedded_configs.json"))
IMN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

def split():
    tr, va = C.get_train_validation_ids(); man = dict(train=sorted(tr), val=sorted(va))
    h = hashlib.sha256(json.dumps(man, sort_keys=True).encode()).hexdigest()
    (CP / "split_manifest.json").write_text(json.dumps(dict(sha256=h, **man), indent=1)); return sorted(tr), sorted(va), h

def load_pair(i, lesion, size, clahe=True):
    """official TRAIN folder only. Returns None when the lesion mask is missing (never a negative target)."""
    gt = C.ground_truth_path(i, lesion, "train")
    if not gt.exists(): return None
    rgb = C.load_rgb(C.image_path(i, "train")); roi, (x, y, w, h) = C.preprocess_idrid_roi(rgb, apply_clahe=clahe)
    m = C.load_ground_truth(i, lesion, "train", rgb.shape[:2])[y:y + h, x:x + w].astype(np.float32)
    return cv2.resize(roi, (size, size), interpolation=cv2.INTER_AREA), (cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.uint8)

def build_model(cfg_model, pretrained=True):
    m = cfg_model
    kw = dict(architecture=m["architecture"], encoder_name=m["encoder_name"], encoder_weights="imagenet" if pretrained else None, in_channels=3,
        num_classes=m["out_channels"], mode=m["mode"], decoder_attention_type=m["decoder_attention_type"])
    for k in ("lesion_refiner_hidden", "lesion_refiner_residual", "attention_hidden", "enable_presence_head", "presence_head_hidden"):
        if k in m: kw[k] = m[k]
    return SMPMultiHead(**kw)

def make_loss(t):
    la = t["lesion_aware_loss"]
    return LesionAwareCombinedLoss(bce_weight=t["bce_weight"], dice_weight=t["dice_weight"], focal_gammas=la["focal_gammas"], focal_alphas=la["focal_alphas"], channel_weights=t["channel_weights"])

def norm_np(img): return torch.from_numpy(((img.astype(np.float32) / 255 - IMN) / STD).transpose(2, 0, 1))
