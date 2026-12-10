## Best-per-lesion training runner

The results reported for this project come from the clean-protocol retraining documented in `docs/RESULTS_REPORT.md` (code: `reproduction/clean_protocol/`).

To **retrain specialists per lesion** (and try to improve each lesion further), use:

- **Runner**: `services/training_service/run_best_per_lesion_training.py`
- **Dataset zip**: `services/training_service/data.zip` (auto-extracted into repo-root `data/`)

### What it does

- Extracts `services/training_service/data.zip` into `<repo>/data/` (IDRiD folder structure expected).
- Trains **one run per lesion** by biasing:
  - Patch mining toward the target lesion (`data.lesion_target_classes`, `lesion_focus_prob`, quota sampling)
  - Loss class-weights toward the target lesion (`loss.class_weights`)
- Writes outputs under an experiment folder (default):
  - `services/training_service/experiments/exp_auto_best_per_lesion_v1/`
  - `.../checkpoints/<run_tag>/<lesion_slug>/`
  - `.../metrics_history/*.csv` (compatible with your curve/report tooling)

### Run

From repo root:

```bash
python3 -m services.training_service.run_best_per_lesion_training
```

Common options:

```bash
# Re-extract data.zip (overwrites <repo>/data/)
python3 -m services.training_service.run_best_per_lesion_training --force_extract

# Train only sparse-lesion specialists
python3 -m services.training_service.run_best_per_lesion_training --lesions "SE,MA,HE"

# Change training length / LR
python3 -m services.training_service.run_best_per_lesion_training --epochs 260 --lr 0.00011
```

### Notes

- This runner uses the existing root `train.py` (5-class output) and **post-processes** `train_history.json`
  into a lesion-specific `metrics_history` CSV so you can plot curves per lesion the same way as your prior experiments.
- If you want true **single-output** models per lesion, we can extend the training pipeline to support that
  (it requires changing loss/metrics handling in `train.py` and the dataset output shape).

