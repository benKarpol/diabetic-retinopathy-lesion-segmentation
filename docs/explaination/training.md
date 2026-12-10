# Training & Architecture

This file explains **how the training pipeline works**, how the **architecture is selected**, and how the **configuration controls** the training behavior.

---

## 1) Where training starts

**Entry point:** `services/training_service/train_engine.py`

High‑level flow:

1. Load JSON config
2. Select lesion target (EX/MA/HE/SE/OD)
3. Build model + loss (router)
4. Create dataset + dataloaders
5. Train epochs with validation
6. Save best checkpoint

**Code references:**

- Config load + args: `train_engine.py` → `parse_args()` + `main()`
- Dataset creation: `train_engine.py` → `IDRiDSegmentationDataset(...)`
- Training loop: `train_engine.py` → `for epoch in range(...)`

### Visual: training flow

```mermaid
flowchart TD
	A[train_engine.py] --> B[Load config + args]
	B --> C[Select target lesion]
	C --> D[build_winning_model + get_winning_loss]
	D --> E[Build IDRiD dataset + loaders]
	E --> F[Train epochs]
	F --> G[Validate]
	G --> H[Save best checkpoint]
```

---

## 2) Architecture selection (router)

The training path uses a **router** to pick the best architecture for each lesion type.

**Code:** `services/training_service/core/model.py` → `build_winning_model()`

### Router logic

- **EX (Hard Exudates)** → Attention‑style U‑Net (fallback to Unet++)
- **OD (Optic Disc)** → Fast U‑Net with ResNet‑18 encoder
- **MA/HE/SE** → Unet++ with EfficientNet‑B4 encoder

This is why training is **lesion‑specific**: each lesion gets the architecture that performed best in experiments.

### Visual: architecture router

```mermaid
flowchart TD
	A[Lesion type] --> B{Which lesion?}
	B -->|EX| C[AttUNet fallback -> Unet++]
	B -->|OD| D[Unet + ResNet18 encoder]
	B -->|MA/HE/SE| E[Unet++ + EfficientNet-B4]
```

---

## 3) Loss selection (lesion‑specific)

**Code:** `core/model.py` → `get_winning_loss()`

- **EX** → `DiceFocalLoss` (harder lesion → focal helps)
- **Others** → `StandardDiceLoss`

This is designed to stabilize learning on rare or noisy lesions.

---

## 4) Configuration controls (what config actually changes)

Even though **architecture is routed**, the config still controls **data + augmentation + optimization**.

**Primary config:** `services/training_service/configs/experiment_config.json`

Key sections:

### `data`

Controls patch size, patch sampling strategy, and lesion‑focused sampling:

- `patch_size`, `patch_sizes`, `patch_size_probs`
- `patches_per_image`
- `lesion_focus_prob`, `lesion_target_prob`
- `lesion_target_classes`, `lesion_target_class_probs`

### `augmentation`

Controls flips, rotation, scaling, noise:

- `rotation_range`
- `scale_range`
- `gaussian_noise_sigma`, `gaussian_noise_prob`
- `horizontal_flip_prob`, `vertical_flip_prob`

### `training`

Training hyperparameters:

- `epochs`
- `batch_size`
- `seed`
- `save_dir`

### `optimizer` / `scheduler`

- Adam optimizer
- Cosine annealing schedule

---

## 5) Training loop (step‑by‑step)

**Code:** `train_engine.py`

### Per batch:

1. Read batch (image + 5‑channel mask)
2. **Select one channel** (target lesion)
3. Forward pass
4. Loss
5. Backprop + optimizer step

Key line:

```
target_mask = masks[:, target_idx : target_idx + 1, :, :]
```

This makes training **single‑lesion**, even though dataset has 5 channels.

### Validation:

- Same channel selection
- No gradients
- Save best model by validation loss

---

## 6) Evaluation model builder (config path)

**Code:** `services/training_service/core/model.py` → `build_model_from_config()`

This is used in evaluation scripts so a config can reproduce the correct model shape:

- `resnet18_unet` → SMP Unet (ResNet18)
- `unetplusplus` → SMP Unet++
- `unet` → SMP Unet

This keeps evaluation compatible with different architectures.

---

## 7) Typical training command (conceptual)

Training is usually invoked by scripts in `services/training_service/`:

- `run_best_per_lesion_training.py`

This script generates per‑lesion configs and calls `train_engine.py` for each lesion.

---

## ✅ Summary (teacher version)

- Training is **per lesion** (one model per lesion)
- A **router** selects the best architecture for each lesion
- Config controls **data, augmentation, optimizer, schedule**
- Dataset yields 5‑channel masks, but training uses **one channel at a time**
- Evaluation uses `build_model_from_config()` to rebuild models from config
