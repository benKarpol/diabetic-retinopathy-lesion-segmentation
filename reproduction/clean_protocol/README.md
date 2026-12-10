# Clean-protocol retraining: recipe reconstruction

**This is a reconstruction.** The script that produced the original checkpoints is not preserved. The recipe below was rebuilt from the config embedded in each
earlier checkpoint (`reproduction/clean_protocol/recipe/checkpoint_embedded_configs.json`, key paths `config.<section>.<key>` as shown). Where the checkpoint is silent, the choice is listed under "Not in the checkpoint". Results are therefore "a clean re-training of the recorded recipe", not a re-run of the original code.

## Protocol (enforced in code, hash-logged)
- Train on the 43 train images of the seed-42 80/20 split of the 54 official training images; validate on the other 11 (IDs 02, 07, 08, 09, 15, 16, 18, 35, 41, 44, 48). Manifest + sha256 `4338e40b…2414` in `split_manifest.json` and in every `configs/*.json`.
- `clean_common.load_pair` reads only `a. Training Set`; `b. Testing Set` is opened for the first time by `eval_clean.py` (timestamp in `logs/TEST_ACCESS_s42.json`), after `thresholds_clean.json` was written (`val_sweep_clean.py`, validation images only). `test_folder_accessed=False` in every training config.
- Images without a mask are skipped, not treated as negatives (SE: 22/43 train, 4/11 val usable; HM: 42/43 train, 11/11 val; MA, EX, OD: 43/11).
- Validation every epoch on full, non-augmented images; best checkpoint by validation Dice @0.5; early stopping with the recorded patience/min_delta; 10 h cap per run (never reached).

## Values per lesion (source key → value)
| Lesion (ckpt) | `data.img_size` | `training.batch_size` | `training.epochs` (cap) | `encoder_lr` / `decoder_lr` | `weight_decay` | `bce_weight`/`dice_weight` | `channel_weights` | `focal_gammas`/`focal_alphas` | `model.freeze_encoder_epochs` | `scheduler` | `early_stopping` patience / min_delta |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MA (`MA_best`) | 640 | 2 | 190 | 3e-5 / 1.1e-4 | 1.2e-4 | .26/.74 | 12.0 | 3.8 / 5.8 | 0 | CosineAnnealingLR | 26 / .0015 |
| HM (`HA_best`) | 640 | 2 | 210 | 3.2e-5 / 1.15e-4 | 1.1e-4 | .30/.70 | 6.4 | 2.9 / 3.4 | 0 | CosineAnnealingLR | 28 / .0012 |
| EX (`HE_best`) | 512 | 4 | 280 | 4e-5 / 1.8e-4 | 8e-5 | .42/.58 | 4.2 | 2.3 / 2.2 | 8 | CosineAnnealingWarmRestarts (T0=20, T_mult=2) | 65 / .0004 |
| SE (`SE_best`) | 512 | 4 | 180 | 3.4e-5 / 1.2e-4 | 9e-5 | .34/.66 | 3.8 | 1.7 / 1.4 | 1 | CosineAnnealingLR | 24 / .001 |
| OD (`OD_best`) | 512 | 4 | 280 | 4e-5 / 1.8e-4 | 8e-5 | .42/.58 | 1.0 | 1.4 / 0.75 | 8 | CosineAnnealingWarmRestarts | 65 / .0004 |

Common: `scheduler.eta_min` 8e-7, `training.gradient_clip` 0.8, `training.amp` false, AdamW (decoupled weight decay; two parameter groups encoder/decoder), `model` = UnetPlusPlus / efficientnet-b4 / `decoder_attention_type` scse / ImageNet encoder weights (local HF cache), mode `lesion_aware` (refiner hidden 24, MA/EX/OD) or `lesion_attention` (attention hidden 24 + presence head hidden 32, HM/SE). Loss = `LesionAwareCombinedLoss` (`bce_weight`·focal + `dice_weight`·Dice) with `training.lesion_aware_loss`. Augmentation = `config.augmentation` via `src/training/augmentation_v2`. Sampling = `training.sampling` (MA: pos weight 12, min pos 5; HM: 8, min 8; SE: 2.1, min 18; EX/OD none) and `training.patch_sampling` (MA crop 512 p=.9 min 4 tries 16; HM p=.82 min 6 tries 14). Presence auxiliary loss for HM (weight .18) and SE (.12). Per-run values actually used are in `configs/*.json`.

## Not in the checkpoint / deviations (all runs)
- Optimizer betas/eps are the AdamW defaults (checkpoint stores only default-valued groups). Epoch-level sampler length (`steps_per_epoch`) is inferred, see sanity check below.
- **Micro-batching:** on Apple MPS batch 4 in one pass stalled (25–147 s/step); all runs use micro-batch 2 with gradient accumulation (effective batch = recorded batch). Documented deviation.
- Validation Dice during training is computed at `img_size` resolution; final thresholds are tuned at full resolution (`val_sweep_clean.py`).
- Inference: direct, single resolution through `evaluation/infer.py`. MA/HM were trained at 640, so 512 and 640 direct sizes were both scored on validation and the better one chosen on validation only (both stored in `thresholds_clean.json`). Sliding-window mode was not re-calibrated (not part of the headline).

## Sanity check (before the queue)
`train_clean.py --sanity N`: steps per epoch EX 11, MA 22, HM 21, SE 6 ; epoch-1 loss for MA 0.785, same range as the earlier checkpoint's recorded history.

## Files
`train_clean.py`, `clean_common.py`, `val_sweep_clean.py` (validation thresholds), `eval_clean.py` (one-shot test run), `configs/`, `logs/` (per-epoch CSV, stdout, `TEST_ACCESS_s42.json`), `thresholds_clean.json`, `results_clean/`.
