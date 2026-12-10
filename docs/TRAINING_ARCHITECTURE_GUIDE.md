# End-to-End Specialist Retinal Lesion Segmentation Pipeline
## Complete Architecture & Training Process Documentation

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Data Pipeline](#data-pipeline)
4. [Training Process](#training-process)
5. [Loss Functions](#loss-functions)
6. [Validation & Metrics](#validation--metrics)
7. [Per-Lesion Specialist Training](#per-lesion-specialist-training)
8. [Configuration System](#configuration-system)

---

## Project Overview

This is a **specialist retinal lesion segmentation pipeline** designed to detect and segment 5 types of retinal lesions from fundus images:

- **MA** (Microaneurysms)
- **HE** (Haemorrhages)
- **EX** (Hard Exudates)
- **SE** (Soft Exudates)
- **OD** (Optic Disc)

The system uses an **end-to-end training approach** with specialized model variants trained per-lesion to maximize performance on specific lesion types. The pipeline supports multiple architectures and implements advanced training techniques like mixed-precision (AMP) training and adaptive learning rate scheduling.

---

## Architecture

### 1. Core Model: AttUNet (Attention U-Net)

The **AttUNet** is the primary architecture, combining a U-Net structure with attention mechanisms for improved lesion localization.

#### Model Components:

```
Input Image (1×1024×1024, RGB)
         ↓
    Encoder Path
    └── Enc Block 1 → Pool 1
    └── Enc Block 2 → Pool 2
    └── Enc Block 3 → Pool 3
    └── Enc Block 4 → Pool 4
         ↓
    Bottleneck + Optional Lesion-Aware Block
         ↓
    Decoder Path (with Attention Gates)
    └── Up4 + AttGate4 + Dec4
    └── Up3 + AttGate3 + Dec3
    └── Up2 + AttGate2 + Dec2
    └── Up1 + AttGate1 + Dec1
         ↓
    Output Heads (5 channels × 1×1 conv)
         ↓
    Sigmoid Activation
         ↓
    Output (5 channels: segmentation maps for each lesion class)
```

#### Key Features:

##### a) **DoubleConv Block**
```python
Conv2d(3×3) → BatchNorm → ReLU → Conv2d(3×3) → BatchNorm → ReLU
```
- Double convolution layer with batch normalization
- Preserves spatial resolution (padding=1)
- Enables deeper feature extraction without pooling

##### b) **WaveletPoolingModule (MWPM)**
Optional multiresolution pooling module combining low and high-frequency cues:

```
Input Feature Map
    ↙            ↘
AvgPool2d    MaxPool2d
    ↓            ↓
  Low       High (Max - Low)
    ↘            ↙
  Concatenate
       ↓
   1×1 Conv → BatchNorm → ReLU
       ↓
  Fused Output
```

**Purpose**: Retains both smoothed features (from average pooling) and edge details (from max pooling), improving small lesion detection.

##### c) **AttentionGate**
Mechanism to suppress irrelevant features during upsampling:

$$\alpha = \sigma(\psi(\text{ReLU}(\theta(x_{skip}) + \phi(g))))$$

Where:
- $x_{skip}$ = Skip connection from encoder
- $g$ = Gating signal from decoder
- $\theta, \phi$ = 1×1 convolutions
- $\alpha$ = Attention coefficient (0-1)

**Output**: $x_{skip} \times \alpha$ (spatially weighted skip connection)

##### d) **LesionAwareBlock**
Multi-dilation bottleneck refinement using 3 parallel branches:

```
Input (448×64×64)
    ├─→ Conv(dilation=1) → branch1
    ├─→ Conv(dilation=2) → branch2
    └─→ Conv(dilation=3) → branch3
         ↓
    Concatenate [branch1, branch2, branch3]
         ↓
    BatchNorm → ReLU → Conv(1×1)
         ↓
    Output (448×64×64)
```

**Purpose**: Capture lesion features at multiple scales, handling both tiny microaneurysms and large hemorrhages.

##### e) **CascadedAttentionModule (CAM)**
Spatial-channel attention mechanism for final decoding:

```
Multi-scale Features
        ↓
  Align to target size
        ↓
    Reduce + Channel Attention + Spatial Attention
        ↓
Output = Features × Spatial_Mask × Channel_Weights
```

Combines:
- **Spatial Attention**: 7×7 convolution → sigmoid (what to focus on spatially)
- **Channel Attention**: Global pooling → FC → sigmoid (which channels matter most)

#### Filter Configuration

The model supports configurable filter sizes for computational efficiency:

| Layer | Lightweight | Standard | Heavy |
|-------|------------|----------|-------|
| Enc1  | 7          | 64       | 256   |
| Enc2  | 14         | 128      | 512   |
| Enc3  | 28         | 256      | 1024  |
| Enc4  | 56         | 512      | 2048  |
| Bottleneck | 112   | 1024     | 4096  |

### 2. Alternative Architectures

#### ResNet18 U-Net
- ResNet18 encoder with ImageNet pretraining
- U-Net decoder with upsampling layers
- Lightweight, fast inference (~60-120ms)

#### UNet++ (Segmentation Models PyTorch)
- Dense connections between encoder and decoder
- Supports multiple encoder backbones (EfficientNet, ResNet, etc.)
- Heavy variant uses EfficientNet-B4 encoder

---

## Data Pipeline

### 1. Dataset Structure

```
data/
├── train/
│   ├── image_1.tif
│   ├── image_1_MA.tif  (Microaneurysms mask)
│   ├── image_1_HE.tif  (Haemorrhages mask)
│   ├── image_1_EX.tif  (Hard Exudates mask)
│   ├── image_1_SE.tif  (Soft Exudates mask)
│   ├── image_1_OD.tif  (Optic Disc mask)
│   ├── image_2.tif
│   └── ...
├── test/
│   └── ...
└── val/
    └── ...
```

All images: **1024×1024 pixels, 3-channel (RGB) or CLAHE-enhanced**
All masks: **Binary (0/255), one file per lesion type per image**

### 2. Data Preprocessing

#### Step 1: Safe Image/Mask Loading
```python
def _safe_read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def _safe_read_mask(path):
    if not path.exists():
        return np.zeros((1, 1), dtype=np.uint8)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (mask > 0).astype(np.uint8)
```

#### Step 2: ROI Crop (Optional)
Extracts the retinal region of interest:
```python
def roi_crop(image, masks, threshold=12):
    # Threshold to binary → Find largest contour
    # Crop image and masks to bounding box
```

**Purpose**: Remove black borders, focus computation on the retina.

#### Step 3: CLAHE Enhancement (Optional)
Applies **Contrast-Limited Adaptive Histogram Equalization** to the green channel:

```python
def apply_clahe_green_channel(image, clip_limit=2.0, grid_size=8):
    green = image[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    image[:, :, 1] = clahe.apply(green)
    return image
```

**Purpose**: Enhance contrast in microaneurysms and other subtle lesions.

#### Step 4: Resize to Standard Size
```python
image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
masks = cv2.resize(masks[c], (512, 512), interpolation=cv2.INTER_NEAREST)
```

### 3. Data Augmentation

Applied **during training** on-the-fly:

#### a) **Geometric Augmentations**
- **Horizontal Flip**: 50% probability
- **Vertical Flip**: 50% probability
- **Rotation**: ±15° random angle
- **Scaling**: 0.9× to 1.1× random scale factor

#### b) **Intensity Augmentations**
- **Gaussian Noise**: $\sigma = 0.01 \times 255$ pixels, 50% probability

#### c) **Smart Patch Extraction**
Multi-scale patch sampling during training:

```
Patch sizes: [128, 256, 512]
Probabilities: [0.55, 0.30, 0.15]
per_image_patches: 16
```

**Algorithm**:
1. Select random patch size (weighted by probability)
2. Lesion-focused sampling (70-85% probability to include target lesion)
3. Extract patch with augmentation applied

### 4. Batch Construction

#### Lesion-Focused Sampling
Ensures each batch contains sufficient positive samples:

```python
min_positive_per_class_per_batch = {
    "MA": 1,  # Microaneurysms: rare, need 1 per batch
    "HE": 1,  # Haemorrhages: need 1 per batch
    "EX": 1,  # Hard Exudates: need 1 per batch
    "SE": 1,  # Soft Exudates: need 1 per batch
}
```

#### Target Probability
- **lesion_focus_prob**: 85% → sampling favors patches with target lesion
- **lesion_target_prob**: 90% → 90% samples are target-positive

### 5. Data Loading

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0,
    pin_memory=True,  # GPU-efficient memory transfer
)
```

Each batch returns:
```python
{
    "image": torch.Tensor,  # (B, 3, 512, 512)
    "mask": torch.Tensor,   # (B, 5, 512, 512) - 5 lesion classes
}
```

---

## Training Process

### 1. Training Loop Overview

```
For each epoch:
  ├── 1. TRAINING PHASE
  │   ├── For each batch:
  │   │   ├── Forward pass (AMP autocast)
  │   │   ├── Compute loss (Dice + Focal)
  │   │   ├── Backward pass (GradScaler)
  │   │   ├── Update weights (Optimizer)
  │   │   └── Compute metrics
  │   └── Average metrics over epoch
  │
  ├── 2. VALIDATION PHASE
  │   ├── Set model.eval()
  │   ├── For each batch:
  │   │   ├── Forward pass (no grad)
  │   │   ├── Optional: Sliding window inference
  │   │   └── Compute metrics
  │   └── Average metrics over epoch
  │
  ├── 3. LEARNING RATE UPDATE
  │   └── Cosine annealing scheduler step
  │
  └── 4. CHECKPOINTING & MODEL SELECTION
      ├── Save last checkpoint
      ├── If metric improves: save best model
      └── Log to CSV
```

### 2. Forward Pass with Mixed Precision (AMP)

```python
with autocast("cuda"):  # Automatic Mixed Precision
    preds = model(images)  # FP16 in early layers, FP32 where needed
    if target_channel_idx is None:
        loss = criterion(preds.float(), targets.float())
    else:
        # Specialist mode: extract single channel
        preds_t = preds[:, :1, :, :]
        targets_t = targets[:, target_channel_idx:target_channel_idx+1, :, :]
        loss = criterion(preds_t.float(), targets_t.float())
```

**Benefits**:
- 50% memory savings
- 2-3× speedup on V100/A100 GPUs
- Maintained accuracy with proper loss scaling

### 3. Backward Pass with Gradient Scaling

```python
scaler = GradScaler('cuda')

# Forward pass (as above)
scaler.scale(loss).backward()  # Scale loss by 2^16
scaler.step(optimizer)          # Unscales gradients
scaler.update()                 # Updates scale factor
```

### 4. Optimization

#### Optimizer: Adam
```python
optimizer = Adam(
    model.parameters(),
    lr=1e-4,           # Base learning rate
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.0,
)
```

#### Scheduler: Cosine Annealing
```python
scheduler = CosineAnnealingLR(
    optimizer,
    T_max=num_epochs,
    eta_min=1e-6,
)
```

Learning rate evolves as:
$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_0 - \eta_{min})\left(1 + \cos\left(\frac{t\pi}{T_{max}}\right)\right)$$

### 5. Complete Training Epoch Function

```python
def train_one_epoch(
    model, loader, criterion, optimizer, device,
    epoch, total_epochs, target_channel_idx=None,
    resume_step=0, save_every_steps=0,
    in_epoch_checkpoint_callback=None
):
    model.train()
    running_loss = 0.0
    confusion = {"tp": zeros, "fp": zeros, "fn": zeros}
    
    for step, batch in enumerate(loader, start=1):
        if resume_step > 0 and step <= resume_step:
            continue  # Resume from checkpoint
            
        images = batch["image"].to(device)
        targets = batch["mask"].to(device)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Forward with AMP
        with autocast("cuda"):
            preds = model(images)
            loss = criterion(preds.float(), targets.float())
        
        # Backward with gradient scaling
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Accumulate metrics
        running_loss += loss.item() * images.size(0)
        batch_conf = compute_batch_confusion(preds.detach(), targets)
        confusion["tp"] += batch_conf["tp"]
        confusion["fp"] += batch_conf["fp"]
        confusion["fn"] += batch_conf["fn"]
        
        # Optional in-epoch checkpointing
        if save_every_steps > 0 and step % save_every_steps == 0:
            in_epoch_checkpoint_callback(step)
    
    avg_loss = running_loss / len(loader.dataset)
    metrics = summarize_metrics(confusion)
    return avg_loss, metrics
```

---

## Loss Functions

### 1. Dice Loss

Measures overlap between predicted and ground truth:

$$\text{Dice} = \frac{2|X \cap Y|}{|X| + |Y|}$$

$$\text{Dice Loss} = 1 - \text{Dice}$$

```python
def dice_loss(pred, target, eps=1e-6):
    intersection = (pred * target).sum(dim=2)
    union = pred.sum(dim=2) + target.sum(dim=2)
    dice = (2.0 * intersection + eps) / (union + eps)
    return 1.0 - dice.mean()
```

**Characteristics**: 
- Robust to class imbalance
- Directly optimizes IoU metric
- Can be weighted per-class

### 2. Focal Loss

Addresses class imbalance by downweighting easy negatives:

$$\text{FL}(p_t) = -\alpha_t(1-p_t)^\gamma \log(p_t)$$

Where:
- $p_t$ = model's probability of true class
- $\alpha$ = balancing factor (0.94 for target lesion)
- $\gamma$ = focusing parameter (2.0-2.4 typical)

```python
def focal_loss(pred, target, alpha, gamma, eps=1e-6):
    pred = torch.clamp(pred, eps, 1.0 - eps)
    pt = target * pred + (1.0 - target) * (1.0 - pred)
    alpha_t = target * alpha + (1.0 - target) * (1.0 - alpha)
    loss = -alpha_t * ((1.0 - pt) ** gamma) * torch.log(pt)
    return loss.mean()
```

**Effect**:
- Hard examples (small lesions) get higher loss weight
- Easy examples (background) get downweighted
- Particularly effective for rare lesions

### 3. Binary Cross-Entropy Loss

Standard pixel-wise classification loss:

$$\text{BCE} = -[y \log(p) + (1-y)\log(1-p)]$$

```python
def bce_loss(pred, target, eps=1e-6):
    pred = torch.clamp(pred, eps, 1.0 - eps)
    return -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred)).mean()
```

### 4. DiceFocalLoss: Hybrid Loss Function

Combines all three losses with per-class weighting:

```python
class DiceFocalLoss(nn.Module):
    def __init__(self, config):
        self.dice_weight = 1.0
        self.focal_weight = 1.0
        self.bce_weight = 0.25
        self.class_weights = [4.0, 4.0, 5.0, 5.0, 0.4]  # Weighted by class rarity
        self.focal_alpha = [0.9, 0.9, 0.92, 0.92, 0.5]
        self.focal_gamma = [2.2, 2.2, 2.3, 2.3, 1.5]
    
    def forward(self, pred, target):
        total_loss = 0.0
        if self.dice_weight > 0:
            total_loss += self.dice_weight * weighted_dice_loss(pred, target, self.class_weights)
        if self.focal_weight > 0:
            total_loss += self.focal_weight * weighted_focal_loss(pred, target, self.focal_alpha, self.focal_gamma)
        if self.bce_weight > 0:
            total_loss += self.bce_weight * weighted_bce_loss(pred, target, self.class_weights)
        return total_loss
```

**Loss Configuration** (from experiment_config.json):
```json
{
  "loss": {
    "dice_weight": 1.0,
    "focal_weight": 1.0,
    "bce_weight": 0.25,
    "class_weights": [4.0, 4.0, 5.0, 5.0, 0.4],
    "focal_alpha": [0.9, 0.9, 0.92, 0.92, 0.5],
    "focal_gamma": [2.2, 2.2, 2.3, 2.3, 1.5]
  }
}
```

---

## Validation & Metrics

### 1. Metric Computation

#### Confusion Metrics
After each batch, compute:

```python
@torch.no_grad()
def compute_batch_confusion(pred, target, threshold=0.5):
    pred_bin = (pred >= threshold).float()
    target_bin = (target >= 0.5).float()
    
    tp = (pred_bin * target_bin).sum(dim=(0, 2, 3))      # True Positives
    fp = pred_bin.sum(dim=(0, 2, 3)) - tp                # False Positives
    fn = target_bin.sum(dim=(0, 2, 3)) - tp              # False Negatives
    
    return {"tp": tp, "fp": fp, "fn": fn}
```

#### Derived Metrics

From $\text{TP}, \text{FP}, \text{FN}$, compute per-class metrics:

**Dice Coefficient** (F1 for segmentation):
$$\text{Dice} = \frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}$$

**IoU (Jaccard Index)**:
$$\text{IoU} = \frac{\text{TP}}{\text{TP} + \text{FP} + \text{FN}}$$

**Precision**:
$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

**Recall** (Sensitivity):
$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

**F1-Score**:
$$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

### 2. Metric Summary

```python
def summarize_metrics(confusion):
    tp = confusion["tp"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    
    dice = 2*tp / (2*tp + fp + fn)
    iou = tp / (tp + fp + fn)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2*precision*recall / (precision + recall)
    
    # Return mean and std across all classes
    return {
        "dice": {"mean": dice.mean(), "std": dice.std()},
        "iou": {"mean": iou.mean(), "std": iou.std()},
        # ... etc
    }
```

### 3. Validation Strategy

#### Standard Validation
Direct forward pass on patches:

```python
@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["mask"].to(device)
        
        preds = model(images)  # (B, 5, 512, 512)
        loss = criterion(preds, targets)
        
        # Compute metrics...
```

#### Sliding Window Validation (Optional)
For larger full images, use overlapping window inference:

```python
@torch.no_grad()
def sliding_window_predict(model, images, window_size=512, overlap=0.5):
    b, c, h, w = images.shape
    
    # Generate window positions with overlap
    stride = int(window_size * (1.0 - overlap))
    x_starts = list(range(0, w - window_size + 1, stride))
    y_starts = list(range(0, h - window_size + 1, stride))
    
    pred_sum = torch.zeros((b, num_channels, h, w), device=images.device)
    pred_count = torch.zeros((b, 1, h, w), device=images.device)
    
    for y in y_starts:
        for x in x_starts:
            patch = images[:, :, y:y+window_size, x:x+window_size]
            out = model(patch)
            pred_sum[:, :, y:y+window_size, x:x+window_size] += out
            pred_count[:, :, y:y+window_size, x:x+window_size] += 1.0
    
    return pred_sum / pred_count.clamp_min(1.0)
```

**Benefits**: Handles full-resolution images, reduces edge artifacts.

### 4. Model Selection Criterion

Two strategies:

**Strategy 1: All-Class Metric**
- Track: DICE (mean across all 5 classes)
- Save best model when metric improves

**Strategy 2: Specialist Metric** (per-lesion training)
- Target: Specific lesion (e.g., "MA")
- Track: `lesion_dice` = DICE for target lesion only
- Save best model when target metric improves

Example from specialist training:
```json
{
  "training": {
    "metric_for_best": "lesion_dice",
    "target_lesion": "MA"
  }
}
```

### 5. CSV Logging

After each epoch, append to `train_history.csv`:

```
epoch,phase,timestamp,loss,lr,dice_hard_exudates,iou_hard_exudates,...,dice_mean,dice_std,...
1,train,2026-04-22T10:00:00,0.423,0.0001,0.52,0.48,...,0.62,0.08,...
1,val,2026-04-22T10:05:00,0.456,0.0001,0.51,0.47,...,0.61,0.09,...
```

---

## Per-Lesion Specialist Training

### 1. Motivation

Instead of a single multi-task model (5 output channels), train 5 specialized models:

- **MA Specialist**: Optimized for microaneurysms (tiny, rare)
- **HE Specialist**: Optimized for haemorrhages (medium, common)
- **EX Specialist**: Optimized for hard exudates (clustered)
- **SE Specialist**: Optimized for soft exudates (diffuse)
- **OD Specialist**: Optimized for optic disc (large, stable)

### 2. Configuration System

#### Base Configuration
`experiment_config.json` defines default hyperparameters:

```json
{
  "model": {
    "name": "resnet18_unet",
    "out_channels": 5,
    "filters": [7, 14, 28, 56],
    "use_mwpm": true,
    "use_cam": true
  },
  "training": {
    "epochs": 200,
    "batch_size": 8,
    "k_folds": 5
  },
  "loss": {
    "dice_weight": 1.0,
    "focal_alpha": [0.9, 0.9, 0.92, 0.92, 0.5]
  }
}
```

#### Per-Lesion Manifest
`per_lesion_manifest_v1.json` defines per-lesion configurations:

```json
{
  "lesions": {
    "MA": {
      "description": "Microaneurysms: Heavy Unet++ Specialist",
      "trials": [
        {
          "name": "ma_heavy_unetplusplus",
          "architecture_profile": "heavy_unetplusplus",
          "optimizer": {"lr": 0.0001},
          "training": {
            "epochs": 190,
            "batch_size": 2,
            "accumulation_steps": 2,
            "k_folds": 1
          },
          "data": {
            "lesion_focus_prob": 0.95,
            "lesion_target_prob": 0.98,
            "patch_sizes": [128, 256, 512],
            "patch_size_probs": [0.65, 0.25, 0.10],
            "patches_per_image": 18,
            "min_positive_per_class_per_batch": {"MA": 2},
            "gaussian_noise_prob": 0.1
          },
          "loss": {"target_weight": 9.0}
        }
      ]
    },
    "HE": { ... },
    "EX": { ... },
    "SE": { ... },
    "OD": { ... }
  }
}
```

### 3. Trial Execution

#### Manifest-Driven Training

```python
def _compose_trial_config(base_config, manifest, lesion, trial):
    cfg = deepcopy(base_config)
    
    # 1. Apply architecture profile
    profile_name = trial.get("architecture_profile")
    profiles = manifest.get("architecture_profiles", {})
    _deep_merge(cfg["model"], profiles[profile_name])
    
    # 2. Merge trial-specific config
    _deep_merge(cfg["model"], trial.get("model", {}))
    _deep_merge(cfg["data"], trial.get("data", {}))
    _deep_merge(cfg["training"], trial.get("training", {}))
    
    # 3. Set specialist mode
    cfg["model"]["out_channels"] = 1          # One channel for target lesion
    cfg["data"]["lesion_target_classes"] = [lesion]
    cfg["data"]["lesion_target_class_probs"] = [1.0]
    cfg["training"]["metric_for_best"] = "lesion_dice"
    cfg["training"]["target_lesion"] = lesion
    
    # 4. Set output paths
    cfg["training"]["save_dir"] = f"checkpoints/per_lesion_v1/{lesion}/{trial['name']}"
    
    return cfg
```

#### Architecture Profiles
Define reusable model templates:

```json
{
  "architecture_profiles": {
    "heavy_unetplusplus": {
      "name": "smp_unetplusplus",
      "encoder_name": "efficientnet-b4",
      "pretrained_encoder": true,
      "out_channels": 1
    },
    "medium_unetplusplus": {
      "name": "smp_unetplusplus",
      "encoder_name": "efficientnet-b2",
      "pretrained_encoder": true,
      "out_channels": 1
    },
    "fast_resnet_unet": {
      "name": "resnet18_unet",
      "pretrained_encoder": true,
      "out_channels": 1
    }
  }
}
```

### 4. Training Pipeline (run_best_per_lesion_training.py)

```python
def main():
    manifest = load_json("per_lesion_manifest_v1.json")
    base_config = load_json("experiment_config.json")
    
    for lesion in ["MA", "HE", "EX", "SE", "OD"]:
        lesion_config = manifest["lesions"][lesion]
        trials = lesion_config.get("trials", [])
        
        print(f"=== Training {lesion} ===")
        
        for trial in trials:
            # 1. Compose full configuration
            trial_config = _compose_trial_config(base_config, manifest, lesion, trial)
            save_config(trial_config, f"configs/generated/{lesion}/{trial['name']}.json")
            
            # 2. Run training command
            cmd = [
                "python", "train_engine.py",
                "--config", f"configs/generated/{lesion}/{trial['name']}.json",
                "--lesion", lesion
            ]
            _run_command(cmd)
            
            # 3. Score and save best checkpoint
            save_dir = Path(trial_config["training"]["save_dir"])
            best_score, best_ckpt = score_trial(save_dir)
            
            if best_score > previous_best.get(lesion, -1.0):
                copy_checkpoint(best_ckpt, f"checkpoints/standard/{lesion}_best.pt")
                print(f"✓ {lesion} improved! New DICE: {best_score:.4f}")
    
    # 4. Generate summary
    save_summary()
```

### 5. Fold-Based Cross-Validation

For each lesion trial:

```python
# Split data into K folds
folds = make_folds(num_samples=1000, k_folds=5, seed=42)
# Or use single holdout split
train_indices, val_indices = make_single_holdout_split(1000, val_ratio=0.2, seed=42)

for fold_idx, (train_idx, val_idx) in enumerate(folds):
    # 1. Build fold-specific loaders
    train_loader, val_loader = build_fold_loaders(
        root_dir, train_idx, val_idx, config, seed
    )
    
    # 2. Train model on fold
    model = build_model_from_config(config["model"])
    
    for epoch in range(num_epochs):
        train_loss = train_one_epoch(model, train_loader, ...)
        val_loss = validate(model, val_loader, ...)
        
        if val_metric > best_val_metric:
            save_checkpoint(model, f"checkpoints/fold_{fold_idx}/best.pt")
    
    # 3. Compute fold metrics
    fold_metrics = evaluate(model, val_loader)
    fold_results.append(fold_metrics)

# 4. Average across folds
cv_summary = {
    "dice_mean": mean([f["dice"] for f in fold_results]),
    "dice_std": std([f["dice"] for f in fold_results]),
    "iou_mean": mean([f["iou"] for f in fold_results]),
    ...
}
save_json(cv_summary, "cv_summary.json")
```

### 6. Results and Improvement Tracking

```python
def score_trial(save_dir: Path):
    """Extract best performance from fold training"""
    best_score = -float('inf')
    best_ckpt = None
    
    for fold_dir in sorted(save_dir.glob("fold_*")):
        history = load_json(fold_dir / "train_history.json")
        val_records = [r for r in history if r["phase"] == "val"]
        fold_best = max(val_records, key=lambda r: r["dice_mean"])
        
        if fold_best["dice_mean"] > best_score:
            best_score = fold_best["dice_mean"]
            best_ckpt = fold_dir / "best_model.pt"
    
    return best_score, best_ckpt
```

**Improvement Tracking**:
```
Previous best (per_lesion_manifest_v1.json):
  MA: 0.4962
  HE: 0.6796
  EX: 0.6796
  SE: 0.7172
  OD: 0.9598

After trial:
  MA: 0.5234 ✓ (IMPROVED +0.0272)
  HE: 0.6750 ✗ (-0.0046)
  ...
```

---

## Configuration System

### 1. YAML/JSON Structure

#### Experiment Config (experiment_config.json)

```json
{
  "model": {
    "name": "resnet18_unet",
    "in_channels": 3,
    "out_channels": 5,
    "dropout": 0.3,
    "filters": [7, 14, 28, 56],
    "use_mwpm": true,
    "use_cam": true,
    "use_dual_encoder": false,
    "use_lesion_aware_block": true,
    "use_imagenet_stem_init": true
  },
  
  "data": {
    "patch_size": 512,
    "patch_sizes": [128, 256, 512],
    "patch_size_probs": [0.55, 0.3, 0.15],
    "patches_per_image": 16,
    "val_ratio": 0.2,
    "lesion_focus_prob": 0.85,
    "lesion_target_prob": 0.9,
    "lesion_target_classes": ["MA", "HE", "EX", "SE"],
    "lesion_target_class_probs": [0.2, 0.25, 0.3, 0.25]
  },
  
  "preprocessing": {
    "roi_threshold": 12,
    "apply_clahe": true,
    "clahe_clip_limit": 2.0,
    "clahe_grid_size": 8
  },
  
  "augmentation": {
    "rotation_range": [-15.0, 15.0],
    "scale_range": [0.85, 1.15],
    "gaussian_noise_sigma": 0.01,
    "gaussian_noise_prob": 0.5,
    "horizontal_flip_prob": 0.5,
    "vertical_flip_prob": 0.5
  },
  
  "training": {
    "epochs": 200,
    "k_folds": 5,
    "batch_size": 8,
    "num_workers": 0,
    "seed": 42
  },
  
  "optimizer": {
    "name": "adam",
    "lr": 1e-4
  },
  
  "scheduler": {
    "name": "cosine"
  },
  
  "loss": {
    "dice_weight": 1.0,
    "focal_weight": 1.0,
    "bce_weight": 0.25,
    "class_weights": [4.0, 4.0, 5.0, 5.0, 0.4],
    "focal_alpha": [0.9, 0.9, 0.92, 0.92, 0.5],
    "focal_gamma": [2.2, 2.2, 2.3, 2.3, 1.5]
  }
}
```

### 2. Configuration Loading

```python
def load_config(config_path: Path) -> Dict:
    """Load JSON configuration"""
    with open(config_path, 'r') as f:
        return json.load(f)

# Usage
config = load_config(Path("experiment_config.json"))
model = build_model_from_config(config["model"])
```

### 3. Deep Merge for Configuration Composition

```python
def _deep_merge(dst: Dict, src: Dict) -> Dict:
    """Recursively merge src into dst"""
    for key, val in src.items():
        if isinstance(val, dict) and isinstance(dst.get(key), dict):
            _deep_merge(dst[key], val)
        else:
            dst[key] = val
    return dst

# Example: Apply architecture profile to base config
base_config = load_config("experiment_config.json")
profile = {
    "filters": [64, 128, 256, 512],
    "use_mwpm": True
}
_deep_merge(base_config["model"], profile)
```

---

## Execution Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│         Start: run_best_per_lesion_training.py              │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ↓
        ┌────────────────────────────────────┐
        │  Load Manifest & Base Config       │
        └────────────┬───────────────────────┘
                     │
        For each lesion (MA, HE, EX, SE, OD):
                     │
                     ↓
        ┌────────────────────────────────────┐
        │  For each trial in lesion config   │
        └────────────┬───────────────────────┘
                     │
                     ↓
        ┌────────────────────────────────────────────┐
        │  1. Compose trial-specific config         │
        │     - Apply architecture profile          │
        │     - Merge trial hyperparameters         │
        │     - Set specialist mode (out_ch=1)      │
        └────────────┬───────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────────────────────────┐
        │  2. Execute: python train_engine.py        │
        │     with generated config                 │
        └────────────┬───────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────────────────────────┐
        │  3. For each fold:                         │
        │     - Load IDRiD dataset                   │
        │     - Split train/val                      │
        │     - Create dataloaders                   │
        └────────────┬───────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────────────────────────┐
        │  4. For each epoch:                        │
        │     - Training loop (AMP, GradScaler)     │
        │     - Compute metrics & loss              │
        │     - Validation loop                     │
        │     - Update learning rate (cosine)       │
        │     - Save if best metric                 │
        │     - Log to CSV                          │
        └────────────┬───────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────────────────────────┐
        │  5. Post-fold: Generate cv_summary.json    │
        │     - Average metrics across folds         │
        │     - Save best checkpoint                │
        └────────────┬───────────────────────────────┘
                     │
                     ↓
        ┌────────────────────────────────────────────┐
        │  6. Score trial & compare to previous best │
        │     - If improved: save to singles/        │
        │     - Track improvement in report          │
        └────────────┬───────────────────────────────┘
                     │
                     ↓
    ┌─────────────────────────────────────────┐
    │  Generate Final Summary                 │
    │  - Per-lesion results                   │
    │  - Improvement tracking                 │
    │  - Failed/interrupted trials            │
    └─────────────────────────────────────────┘
```

---

## Summary

This comprehensive pipeline provides:

1. **Multiple architectures**: AttUNet, ResNet18-UNet, UNet++ with variants
2. **Advanced training**: Mixed precision, gradient scaling, cosine annealing
3. **Sophisticated loss**: Hybrid Dice+Focal+BCE with per-class weighting
4. **Smart data handling**: Multi-scale patches, lesion-focused sampling, on-the-fly augmentation
5. **Flexible evaluation**: Per-class metrics, sliding window inference
6. **Specialist training**: Per-lesion models optimized for specific tasks
7. **Configuration system**: Manifests, profiles, deep merging for easy experimentation
8. **Comprehensive logging**: CSV history, JSON summaries, checkpoint management

The system is designed to maximize performance on retinal lesion segmentation through specialized modeling, intelligent data sampling, and extensive hyperparameter management.
