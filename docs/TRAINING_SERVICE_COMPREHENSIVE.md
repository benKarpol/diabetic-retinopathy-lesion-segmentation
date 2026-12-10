# Training Service: Entry Point → Architectures → 5 Checkpoints

This document explains **exactly how the training service works**, starting from the entrypoint, through model selection, and ending with the **5 final checkpoint files**.

---

## 1) Main entrypoint (orchestrator)

**File:** `services/training_service/run_best_per_lesion_training.py`

**Command (from repo root):**
```bash
python3 services/training_service/run_best_per_lesion_training.py
```

**What it does:**
- Loads **manifest**: `services/training_service/configs/per_lesion_manifest_v1.json`
- Loads **base config**: `services/training_service/configs/experiment_config.json`
- Generates per‑lesion configs under: `services/training_service/configs/generated/`
- Runs **train_engine.py** once per lesion
- Copies the best result into a final “production” checkpoint folder

**Optional flags:**
- `--lesions "MA,HE,EX"` → train only specific lesions
- `--dry_run` → generate configs and print commands without training
- `--manifest <path>` / `--base_config <path>` → custom configs

---

## 2) Lesion loop + per‑lesion config generation

The entrypoint loops over each lesion in the manifest (typically **MA, HE, EX, SE, OD**):

1. Picks the first trial from the manifest for that lesion.
2. Merges:
   - base config (experiment_config.json)
   - trial overrides (optimizer, training, data, loss)
3. Writes a per‑lesion config:
   ```
   services/training_service/configs/generated/config_{LESION}.json
   ```

**Example generated file:**
```
services/training_service/configs/generated/config_MA.json
```

---

## 3) Training engine (single lesion run)

**File:** `services/training_service/train_engine.py`

The entrypoint calls it as a subprocess:

```bash
python3 services/training_service/train_engine.py \
  --config services/training_service/configs/generated/config_MA.json \
  --root .
```

### Inside `train_engine.py`
- Loads the config JSON
- Builds the **specialist architecture** using:
  - `services/training_service/core/model.py`
- Loads dataset with lesion‑focused sampling:
  - `services/training_service/core/dataset.py`
- Trains a **single‑output model** for the target lesion
- Writes the best checkpoint for that lesion

---

## 4) Architecture routing (how each lesion picks a model)

**File:** `services/training_service/core/model.py`

Function used:
```python
build_winning_model(lesion_type)
```

This selects a different architecture for each lesion. Typical mapping:

| Lesion | Architecture (High‑level) | Purpose |
|--------|---------------------------|---------|
| MA | Heavy U‑Net++ / AttUNet | Tiny lesions, high detail |
| HE | Medium U‑Net++ | Moderate lesion size |
| EX | Specialized Attention/Strict model | Hard exudates emphasis |
| SE | Heavy U‑Net++ | Similar scale to MA |
| OD | ResNet‑UNet | Large optic disc structure |

> The exact architecture is defined in `core/model.py` and can be updated there if needed.

---

## 5) Checkpoint outputs (the 5 final files)

### A) Raw best checkpoint per lesion
Each lesion’s **raw best** is written here:
```
checkpoints/raw/{LESION}_raw_best.pt
```

Example:
```
checkpoints/raw/MA_raw_best.pt
```

### B) Final production checkpoints (frontend naming)
The entrypoint copies those raw checkpoints into:
```
checkpoints/production/
```

**Final 5 files:**
```
checkpoints/production/
├── MA_best.pt
├── HE_best.pt   (hemorrhages, HE)
├── HE_best.pt   (hard exudates, EX)
├── SE_best.pt
└── OD_best.pt
```

⚠️ Note: due to frontend naming quirks, the mapping is:
- **HE (hemorrhages)** → `HE_best.pt`
- **EX (hard exudates)** → `HE_best.pt`

This is defined in `run_best_per_lesion_training.py` as `frontend_name_map`.

---

## 6) Full run summary

### ✅ Entry point
```
services/training_service/run_best_per_lesion_training.py
```

### ✅ For each lesion
```
1) Generate config
2) Spawn train_engine.py
3) Train single‑output lesion specialist
4) Save raw checkpoint
5) Copy to production checkpoint
```

### ✅ Final checkpoint location
```
checkpoints/production/
```

---

## 7) Quick commands

### Full run (all 5 lesions)
```bash
python3 services/training_service/run_best_per_lesion_training.py
```

### Dry run (no training)
```bash
python3 services/training_service/run_best_per_lesion_training.py --dry_run
```

### Specific lesions only
```bash
python3 services/training_service/run_best_per_lesion_training.py --lesions "MA,HE,OD"
```

---

## 8) Key files summary

| File | Purpose |
|------|---------|
| `run_best_per_lesion_training.py` | Orchestrates 5 lesion runs, generates configs, copies best checkpoints |
| `train_engine.py` | Performs training for one lesion |
| `core/model.py` | Chooses architecture for each lesion |
| `core/dataset.py` | Loads IDRiD dataset with lesion‑focused sampling |
| `configs/per_lesion_manifest_v1.json` | Defines per‑lesion trial hyperparameters |
| `configs/experiment_config.json` | Base config merged into trials |

---

## 9) Troubleshooting

| Issue | Fix |
|------|-----|
| `FileNotFoundError: per_lesion_manifest_v1.json` | Run from repo root or pass `--manifest` |
| CUDA out of memory | Reduce batch size in manifest or base config |
| No checkpoint created | Check data paths and ensure images exist in `data/` |
| Frontend expects different names | Use `checkpoints/production/` mapping |

---

## ✅ Bottom line

**You run one command** (`run_best_per_lesion_training.py`), and the system:
1. Builds configs
2. Trains 5 specialist architectures
3. Produces **5 final checkpoint files** in `checkpoints/production/`
