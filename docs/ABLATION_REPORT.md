# EX ablation report (clean protocol)

Extracted from [`RESULTS_REPORT.md`](RESULTS_REPORT.md). All numbers come from `ablation_*.csv` in [`results/tables/`](../results/tables); figures: [`ablation_val_dice_bar.png`](../results/figures/ablation_val_dice_bar.png) and [`ablation_training_curves.png`](../results/figures/ablation_training_curves.png). Code: `reproduction/clean_protocol/train_ablation_clean.py`, `ablation_eval.py`, `summarize_clean.py`.

## 10. EX ablation on the clean protocol

Budget: 60 epochs per run (clean EX baseline ran 136 epochs; capped because the schedule restarts at 20 and 60 epochs), same split, seed(s) and early-stopping rule; variant thresholds tuned per run on validation; test run once per final model at the very end. Paired bootstrap over images (2000, seed 42) for the single-seed differences.

| config | n_seeds | seeds | val_dice_mean | val_dice_min | val_dice_max | val_delta_vs_baseline | test_dice_mean | test_dice_min | test_dice_max | test_delta_vs_baseline | val_delta_boot_lo | val_delta_boot_hi | val_delta_exceeds_noise | test_delta_boot_lo | test_delta_boot_hi | test_delta_exceeds_noise |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 2 | 42 7 | 0.589 | 0.576 | 0.602 | 0.000 | 0.563 | 0.550 | 0.576 | 0.000 | n/a | n/a | n/a | n/a | n/a | n/a |
| dice_only | 2 | 42 7 | 0.633 | 0.627 | 0.639 | 0.044 | 0.570 | 0.554 | 0.586 | 0.007 | 0.020 | 0.078 | True | -0.012 | 0.024 | False |
| no_clahe | 2 | 42 7 | 0.587 | 0.549 | 0.625 | -0.003 | 0.566 | 0.543 | 0.590 | 0.003 | -0.026 | 0.030 | False | -0.009 | 0.016 | False |
| no_pretrain | 2 | 42 7 | 0.320 | 0.320 | 0.321 | -0.269 | 0.309 | 0.296 | 0.322 | -0.254 | -0.325 | -0.220 | True | -0.301 | -0.211 | True |
| pos_sampling | 2 | 42 7 | 0.612 | 0.590 | 0.634 | 0.023 | 0.571 | 0.558 | 0.583 | 0.008 | 0.006 | 0.043 | False | 0.000 | 0.016 | False |

Validation (`ablation_val_results.csv`):

| run_seed | best_epoch | epochs_run | val_dice_macro | threshold | val_AUPR_binned |
|---|---|---|---|---|---|
| EX_baseline_s42 | 53 | 60 | 0.602 | 0.240 | 0.716 |
| EX_dice_only_s42 | 38 | 60 | 0.627 | 0.330 | 0.677 |
| EX_no_clahe_s42 | 47 | 60 | 0.625 | 0.280 | 0.720 |
| EX_no_pretrain_s42 | 41 | 60 | 0.321 | 0.720 | 0.407 |
| EX_pos_sampling_s42 | 50 | 60 | 0.634 | 0.330 | 0.726 |
| EX_baseline_s7 | 55 | 60 | 0.576 | 0.380 | 0.674 |
| EX_dice_only_s7 | 48 | 60 | 0.639 | 0.290 | 0.697 |
| EX_no_clahe_s7 | 55 | 60 | 0.549 | 0.370 | 0.648 |
| EX_no_pretrain_s7 | 47 | 60 | 0.320 | 0.470 | 0.347 |
| EX_pos_sampling_s7 | 59 | 60 | 0.590 | 0.380 | 0.708 |

Test (`ablation_test_results.csv`):

| run_seed | threshold | test_dice_mean | test_dice_sd |
|---|---|---|---|
| EX_baseline_s42 | 0.240 | 0.576 | 0.175 |
| EX_dice_only_s42 | 0.330 | 0.586 | 0.162 |
| EX_no_clahe_s42 | 0.280 | 0.590 | 0.152 |
| EX_no_pretrain_s42 | 0.720 | 0.296 | 0.162 |
| EX_pos_sampling_s42 | 0.330 | 0.583 | 0.169 |
| EX_baseline_s7 | 0.380 | 0.550 | 0.160 |
| EX_dice_only_s7 | 0.290 | 0.554 | 0.190 |
| EX_no_clahe_s7 | 0.370 | 0.543 | 0.162 |
| EX_no_pretrain_s7 | 0.470 | 0.322 | 0.174 |
| EX_pos_sampling_s7 | 0.380 | 0.558 | 0.152 |


## 11. Ablation claims and their status

| Statement | Status | Evidence |
|---|---|---|
| EX ablation 'dice_only' changes validation Dice relative to the clean baseline | VERIFIED | val Δ = +0.044, paired-bootstrap 95% CI [+0.020, +0.078] (`ablation_summary.csv`); labelled by the rule: |delta| larger than the seed-to-seed range of baseline and variant (n_seeds=2), or bootstrap CI excluding 0 when n_seeds=1 |
| EX ablation 'no_clahe' changes validation Dice relative to the clean baseline | UNDETERMINED | val Δ = -0.003, paired-bootstrap 95% CI [-0.026, +0.030] (`ablation_summary.csv`); not labelled significant: |delta| is not larger than the seed-to-seed range of baseline and variant (the bootstrap CI shown can still exclude 0) |
| EX ablation 'no_pretrain' changes validation Dice relative to the clean baseline | VERIFIED | val Δ = -0.269, paired-bootstrap 95% CI [-0.325, -0.220] (`ablation_summary.csv`); labelled by the rule: |delta| larger than the seed-to-seed range of baseline and variant (n_seeds=2), or bootstrap CI excluding 0 when n_seeds=1 |
| EX ablation 'pos_sampling' changes validation Dice relative to the clean baseline | UNDETERMINED | val Δ = +0.023, paired-bootstrap 95% CI [+0.006, +0.043] (`ablation_summary.csv`); not labelled significant: |delta| is not larger than the seed-to-seed range of baseline and variant (the bootstrap CI shown can still exclude 0) |

## 12. Deviations and limitations

- Reconstructed recipe (config values recovered from the configuration embedded in earlier checkpoints; optimizer betas/eps and the `steps per epoch` convention inferred); not the original script.
- Micro-batch 2 with gradient accumulation instead of one pass at batch 4 (MPS memory); effective batch as recorded.
- Validation Dice used for early stopping is computed at training resolution; thresholds are tuned at full resolution afterwards.
- SE: 22 train / 4 validation images with masks; HM: one train image without mask skipped.
- MA and HM were trained at 640 px; 640 vs 512 direct inference was compared on validation and chosen there (`validation_thresholds_clean.csv`).
- Sliding-window test pass (if present) is a second test pass of the same final models, using sliding thresholds tuned on validation beforehand.
- Validation variants V0/V5/V6 were dropped after OD and EX because sliding inference took about 5 times longer than at the start on this machine.
- Timing was measured on the same machine as training; see `timing_clean.csv` for conditions.
- UI screenshots use the clean seed-42 checkpoints and clean thresholds through the app's `DR_STANDARD_CKPT_DIR` / `DR_THRESHOLDS_FILE` overrides; the app runs 512-px direct inference for all lesions.
- Model weights of the ablation runs are not released; their metrics and per-epoch logs are in `results/`.


