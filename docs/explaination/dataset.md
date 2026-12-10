# Dataset (IDRiD FAF/Fundus)

This project uses the IDRiD retinal fundus dataset as the primary training source for lesion segmentation. The dataset is small (81 labeled training images), so the pipeline uses **patch sampling** and **aggressive augmentation** to increase effective training diversity while preserving lesion structure.

## 📁 Dataset layout expected by the training service

The training pipeline expects the original IDRiD folder structure under the repo `data/` directory:

```
data/
  1. Original Images/
    a. Training Set/
    b. Testing Set/
  2. All Segmentation Groundtruths/
    a. Training Set/
      1. Microaneurysms/
      2. Haemorrhages/
      3. Hard Exudates/
      4. Soft Exudates/
      5. Optic Disc/
    b. Testing Set/
      ... (same as train)
```

**Where in code:**

- Dataset indexing and path mapping: `services/training_service/core/dataset.py` → `IDRiDSegmentationDataset._build_index()`
- Class/lesion mapping: `services/training_service/core/dataset.py` → `CLASS_INFO`

## ✅ How the dataset is used

The main training path is the **training service**, which builds a patch-based dataset and applies augmentation at training time.

**Where in code:**

- Training entry: `services/training_service/train_engine.py` → `IDRiDSegmentationDataset(...)`
- Dataset definition: `services/training_service/core/dataset.py` → `class IDRiDSegmentationDataset`

### What each sample contains

Each sample provides:

- **Image**: RGB fundus image
- **Mask**: 5-channel mask for lesions + optic disc
  - MA (microaneurysm)
  - HE (haemorrhages)
  - EX (hard exudates)
  - SE (soft exudates)
  - OD (optic disc)

**Where in code:**

- Mask reading + multi-class stacking: `services/training_service/core/dataset.py` → `_load_full_sample()`
- Binary mask reading: `services/training_service/core/dataset.py` → `_safe_read_mask()`

## 🧩 How the small dataset problem is handled

Because IDRiD has only **81 labeled training images**, the pipeline increases the effective training set using **patch sampling**, **balanced lesion focus**, and **augmentation**.

### Quick mental model (teacher view)

Think of each full retinal image as a **big canvas**, but lesions are **tiny and sparse**. If we always feed the full image, most pixels are background and the model sees very few lesion pixels. So we:

1. **Cut many small patches** from each image.
2. **Bias patches toward lesion pixels** so the model sees lesions frequently.
3. **Randomly augment each patch** to simulate new images.

This turns 81 images into **thousands** of diverse training samples without collecting new data.

### 1) Patch sampling (multiple patches per image)

Instead of training on full images, the dataset yields multiple random patches per image (default: 16 patches per image). This increases the number of distinct training samples and helps capture more lesion pixels.

#### How it works step-by-step

1. The dataset length is multiplied: `len(dataset) = num_images * patches_per_image`.
2. Each training item **selects an image** and **extracts one patch** from it.
3. Patch size is randomly chosen from `data.patch_sizes` with probabilities `data.patch_size_probs`.
4. The patch is resized back to `patch_size` (e.g., 512) so the model always gets a fixed input size.

This is why you see both `patch_sizes` **and** `patch_size` in the config. Patch size sampling creates variety; resizing keeps model input consistent.

**Where in code:**

- Patch sampling: `services/training_service/core/dataset.py` → `_extract_patch()`
- Multiplying dataset length: `services/training_service/core/dataset.py` → `__len__()`
- Default config values: `services/training_service/configs/experiment_config.json` → `data.patches_per_image`

### 2) Lesion-focused sampling

To avoid patches with no lesions (very common in IDRiD), the sampler biases patches toward lesion areas.

#### How it decides the crop

Inside `_extract_patch()` the code uses **two gates**:

1. **Targeted lesion crop** (`lesion_target_prob`):

- It picks a lesion class (MA/HE/EX/SE) using `lesion_target_class_probs`.
- Then it centers a patch around a pixel where that lesion exists.

2. **General lesion crop** (`lesion_focus_prob`):

- If the first gate doesn’t fire, it may still center on **any lesion pixel**.

3. **Fallback random crop**:

- If no lesion pixels exist (or probability fails), it samples a random patch.

This makes sure the model sees **enough lesion pixels** while still learning normal background.

**Where in code:**

- Lesion-focused crop and class targeting: `services/training_service/core/dataset.py` → `_extract_patch()`
- Controls: `services/training_service/configs/experiment_config.json`
  - `data.lesion_focus_prob`
  - `data.lesion_target_prob`
  - `data.lesion_target_classes`
  - `data.lesion_target_class_probs`

### 3) Multi-scale patch sizes

Small lesions are easier to detect when using smaller crops. The config enables a mix of patch sizes (128 / 256 / 512).

Smaller crops **zoom in** on lesions, while larger crops provide **context** (vessels, macula region, optic disc). Mixing sizes makes the model better at both localization and context.

**Where in code:**

- Multi-size selection: `services/training_service/core/dataset.py` → `_extract_patch()`
- Config: `services/training_service/configs/experiment_config.json` → `data.patch_sizes`, `data.patch_size_probs`

### 4) Data augmentation (geometry + noise)

Random flips, rotation, scaling, and noise help prevent overfitting to the 81 images.

#### What exactly is applied

The training dataset applies these augmentations to **both image and masks** to keep alignment correct:

- **Horizontal flip / Vertical flip**
- **Rotation** (random angle in range)
- **Scaling** (random zoom in/out)
- **Gaussian noise** (small intensity noise)

This is all controlled by the `augmentation` block in config.

**Where in code:**

- Augmentation primitives: `services/training_service/core/dataset.py` → `augment_image_and_masks()`
- Config: `services/training_service/configs/experiment_config.json` → `augmentation.*`

### 5) (Optional) Multi-version augmentation for binary-lesion models

The binary-lesion dataset path (used for per-lesion DeepLabV3+) explicitly creates **9 augmentation versions per image** to simulate larger datasets.

**Where in code:**

- Binary dataset and 9x augmentation strategy: `src/data/idrid_binary_dataset.py`
  - `IDRiDBinaryLesionDataset` + `_get_augmentation_transform()`
  - `get_train_loader(augmentation_versions=...)`

### 6) Heavy augmentation pipeline (v2 transforms)

There is an alternative v2 augmentation pipeline (elastic, perspective, color jitter, noise, random erasing) designed for **small retinal datasets**.

**Where in code:**

- `src/training/augmentation_v2.py` → `get_training_augmentation()`
- `src/data/idrid_albumentations.py` → `IDRiDV2Dataset` (tv_tensors + patch sampling)

## ✅ Summary (Dataset workflow)

1. Training loads IDRiD images + lesion masks from `data/`
2. Images are cropped to ROI and optionally CLAHE-preprocessed
3. Multiple patches are sampled per image, biased toward lesions
4. Augmentation is applied on each patch
5. Final tensors are normalized for training

## 🗺️ Visual flow (dataset pipeline)

```mermaid
flowchart TD
  A[IDRiD image + masks] --> B[ROI crop + optional CLAHE]
  B --> C{Patch sampling}
  C -->|Lesion-targeted| D[Center patch on target lesion]
  C -->|Lesion-focused| E[Center patch on any lesion]
  C -->|Fallback| F[Random patch]
  D --> G[Resize to patch_size]
  E --> G
  F --> G
  G --> H[Augment: flip/rotate/scale/noise]
  H --> I[Normalize + tensor]
  I --> J[Model training]
```

## 🧠 Why this works (simple intuition)

- **Patch sampling** makes the training set _feel big_ without extra data.
- **Lesion-focused crops** fight class imbalance (lesion pixels are rare).
- **Augmentation** stops the model from memorizing the 81 training images.

Together these strategies make the model robust even with very limited labeled data.

**Key files to look at:**

- `services/training_service/core/dataset.py` (main dataset pipeline)
- `services/training_service/configs/experiment_config.json` (data/augmentation config)
- `src/data/idrid_binary_dataset.py` (per-lesion binary training with 9x augmentation)
- `src/data/idrid_dataset.py` (simple multi-mask dataset loader)
- `src/training/augmentation_v2.py` (heavy augmentations for tiny datasets)
