# Results report: clean-protocol training and evaluation of five lesion segmenters

This report documents how the models in this repository were trained and evaluated, and every number in it comes from a CSV file in [`results/tables/`](../results/tables) (file names below are relative to that folder), [`results/run_table.csv`](../results/run_table.csv) or [`results/training_logs/`](../results/training_logs). Figures are in [`results/figures/`](../results/figures). The code that produced the results is in [`reproduction/clean_protocol/`](../reproduction/clean_protocol).

Claims in Section 11 are labelled VERIFIED, CONTRADICTED or UNDETERMINED from the data in these tables only.

## 1. Protocol and provenance

- Split: official IDRiD segmentation training set (54 images) split 43 train / 11 validation with seed 42 (`train_val` ids reproduced from the repository's `make_train_val_datasets`); official test set = 27 images (IDRiD_55–81). Split manifest sha256: `4338e40bfc62ffb7a630b2245b4bcf0e5ca5454c48e9755f69f7e3c9b01e2414` (identical in every run config).
- Usable images per lesion (missing masks skipped, never used as negatives): EX: 43 train / 11 val; HE: 42 train / 11 val; MA: 43 train / 11 val; OD: 43 train / 11 val; SE: 22 train / 4 val.
- Training used only the 43 train images; validation each epoch on the full non-augmented validation images; best checkpoint by validation Dice@0.5 at training resolution; thresholds and inference size chosen on the 11 validation images only (`validation_thresholds_clean.csv`); the test folder was first opened by `eval_clean.py` after `thresholds_clean.json` was written (`results/tables/test_access_log.csv`).
- Device: mps (Apple GPU); torch 2.15.0; training runs between 2026-12-09T00:02 and 2026-12-10T02:48.

### First test access per evaluation (`results/tables/test_access_log.csv`)

| evaluation | first_test_access | thresholds_file_mtime | thresholds_frozen_before_first_access | split_sha256 |
|---|---|---|---|---|
| direct (seed-42 models, all 5 lesions) | 2026-12-09T08:50:21 | 2026-12-09T08:50:00 | yes | 4338e40bfc62ffb7a630b2245b4bcf0e5ca5454c48e9755f69f7e3c9b01e2414 |
| sliding (seed-42 models, second pass) | 2026-12-09T16:42:27 | 2026-12-09T12:11:18 | yes | n/a |
| direct (seed-7 EX and SE models, own validation thresholds) | 2026-12-10T08:40:06 | 2026-12-10T08:40:00 | yes | 4338e40bfc62ffb7a630b2245b4bcf0e5ca5454c48e9755f69f7e3c9b01e2414 |
| ablation EX_baseline_s42 (own validation threshold) | 2026-12-09T16:41:33 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_dice_only_s42 (own validation threshold) | 2026-12-09T16:41:45 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_no_clahe_s42 (own validation threshold) | 2026-12-09T16:41:56 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_no_pretrain_s42 (own validation threshold) | 2026-12-09T16:42:06 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_pos_sampling_s42 (own validation threshold) | 2026-12-09T16:42:15 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_baseline_s7 (own validation threshold) | 2026-12-10T02:55:27 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_dice_only_s7 (own validation threshold) | 2026-12-10T02:55:36 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_no_clahe_s7 (own validation threshold) | 2026-12-10T02:55:43 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_no_pretrain_s7 (own validation threshold) | 2026-12-10T02:55:51 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |
| ablation EX_pos_sampling_s7 (own validation threshold) | 2026-12-10T02:55:59 | 2026-12-10T02:55:24 | see note: val results file last modified | n/a |

### Thresholds (`validation_thresholds_clean.csv`, tuned on the 11 validation images only)

| lesion | threshold | inference_size_px | val_dice_macro_tuned | val_dice_macro_at_0_5 | val_AUPR_pooled_binned | n_val_images |
|---|---|---|---|---|---|---|
| OD | 0.510 | 512 | 0.961 | 0.961 | 0.989 | 11 |
| EX | 0.300 | 512 | 0.662 | 0.651 | 0.749 | 11 |
| SE | 0.370 | 512 | 0.553 | 0.538 | 0.562 | 4 |
| HE | 0.250 | 640 | 0.392 | 0.376 | 0.346 | 11 |
| MA | 0.310 | 640 | 0.331 | 0.324 | 0.215 | 11 |

## 2. Training runs (`results/run_table.csv`, histories in `results/training_logs/`)

| run | epochs_run | epoch_cap | best_epoch | best_val_dice_0_5_train_res | hours | batch_size | micro_batch | encoder_lr | decoder_lr | seed | stopped_by | wall_time_cap_hit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EX_clean_s42 | 136 | 280 | 71 | 0.709 | 2.464 | 4 | 2 | 0.000 | 0.000 | 42 | early stopping | no |
| EX_clean_s7 | 160 | 280 | 95 | 0.699 | 3.033 | 4 | 2 | 0.000 | 0.000 | 7 | early stopping | no |
| HE_clean_s42 | 52 | 210 | 24 | 0.453 | 0.352 | 2 | 2 | 0.000 | 0.000 | 42 | early stopping | no |
| MA_clean_s42 | 88 | 190 | 84 | 0.429 | 0.676 | 2 | 2 | 0.000 | 0.000 | 42 | early stopping | no |
| OD_clean_s42 | 208 | 280 | 172 | 0.961 | 4.337 | 4 | 2 | 0.000 | 0.000 | 42 | early stopping | no |
| SE_clean_s42 | 77 | 180 | 53 | 0.631 | 0.255 | 4 | 2 | 0.000 | 0.000 | 42 | early stopping | no |
| SE_clean_s7 | 109 | 180 | 85 | 0.643 | 0.698 | 4 | 2 | 0.000 | 0.000 | 7 | early stopping | no |
| EX_baseline_s42 | 60 | 60 | 53 | 0.668 | 1.086 | 4 | 2 | 0.000 | 0.000 | 42 | epoch cap/other | no |
| EX_baseline_s7 | 60 | 60 | 55 | 0.627 | 1.012 | 4 | 2 | 0.000 | 0.000 | 7 | epoch cap/other | no |
| EX_dice_only_s42 | 60 | 60 | 38 | 0.660 | 0.614 | 4 | 2 | 0.000 | 0.000 | 42 | epoch cap/other | no |
| EX_dice_only_s7 | 60 | 60 | 48 | 0.699 | 1.264 | 4 | 2 | 0.000 | 0.000 | 7 | epoch cap/other | no |
| EX_no_clahe_s42 | 60 | 60 | 47 | 0.679 | 0.688 | 4 | 2 | 0.000 | 0.000 | 42 | epoch cap/other | no |
| EX_no_clahe_s7 | 60 | 60 | 55 | 0.589 | 0.800 | 4 | 2 | 0.000 | 0.000 | 7 | epoch cap/other | no |
| EX_no_pretrain_s42 | 60 | 60 | 41 | 0.268 | 0.731 | 4 | 2 | 0.000 | 0.000 | 42 | epoch cap/other | no |
| EX_no_pretrain_s7 | 60 | 60 | 47 | 0.310 | 0.661 | 4 | 2 | 0.000 | 0.000 | 7 | epoch cap/other | no |
| EX_pos_sampling_s42 | 60 | 60 | 50 | 0.683 | 1.002 | 4 | 2 | 0.000 | 0.000 | 42 | epoch cap/other | no |
| EX_pos_sampling_s7 | 60 | 60 | 59 | 0.622 | 1.942 | 4 | 2 | 0.000 | 0.000 | 7 | epoch cap/other | no |

Optimizer: AdamW (betas 0.9/0.999, eps 1e-8, per-lesion weight decay, two parameter groups encoder/decoder; see `optimizer` column of the run table). Micro-batch 2 with gradient accumulation to the recorded batch size (memory deviation on Apple MPS).

## 3. Clean test results, direct inference (`test_metrics_clean_direct.csv`, `test_per_image_clean_direct.csv`)

| lesion | threshold | n | Dice_macro_mean | Dice_macro_sd | Dice_micro | IoU_macro_mean | AUPR_macro_mean | AUPR_micro_pooled_binned20000 | AUPR_pooled_exact_in_fundus |
|---|---|---|---|---|---|---|---|---|---|
| MA | 0.310 | 27 | 0.346 | 0.097 | 0.360 | 0.213 | 0.272 | 0.246 | 0.252 |
| HE | 0.250 | 27 | 0.425 | 0.176 | 0.487 | 0.286 | 0.408 | 0.445 | 0.451 |
| EX | 0.300 | 27 | 0.596 | 0.178 | 0.728 | 0.444 | 0.649 | 0.788 | 0.789 |
| SE | 0.370 | 14 | 0.453 | 0.277 | 0.590 | 0.329 | 0.466 | 0.565 | 0.565 |
| OD | 0.510 | 27 | 0.963 | 0.024 | 0.964 | 0.929 | 0.996 | 0.994 | n/a |

Dice_micro = pooled Dice over all test pixels; AUPR_pooled_exact_in_fundus = exact (unbinned) pooled AUPR inside the fundus mask; SE uses the test images that have an SE mask.

## 4. Direct vs sliding-window inference

Validation (`direct_vs_sliding_val_clean.csv`):

| lesion | sliding_threshold | sliding_val_dice | sliding_val_AUPR | sliding_sec_per_image | direct_threshold | direct_val_dice | direct_val_AUPR | direct_sec_per_image |
|---|---|---|---|---|---|---|---|---|
| MA | 0.050 | 0.008 | 0.001 | 19.735 | 0.100 | 0.279 | 0.159 | 0.586 |
| HE | 0.110 | 0.064 | 0.027 | 20.125 | 0.250 | 0.352 | 0.311 | 0.607 |
| EX | 0.060 | 0.262 | 0.218 | 52.291 | 0.300 | 0.662 | 0.749 | 1.529 |
| SE | 0.100 | 0.018 | 0.006 | 99.539 | 0.370 | 0.553 | 0.562 | 1.318 |
| OD | 0.050 | 0.006 | 0.021 | 198.978 | 0.510 | 0.961 | 0.989 | 1.585 |

Test (`direct_vs_sliding_test_clean.csv`; sliding is a second pass of the same final models with sliding thresholds tuned on validation beforehand):

| lesion | sliding_threshold | sliding_test_Dice_macro | sliding_test_Dice_pooled | sliding_test_AUPR_macro | direct_threshold | direct_test_Dice_macro | direct_test_Dice_pooled | direct_test_AUPR_macro |
|---|---|---|---|---|---|---|---|---|
| MA | 0.050 | 0.010 | 0.010 | 0.002 | 0.310 | 0.346 | 0.360 | 0.272 |
| HE | 0.110 | 0.086 | 0.060 | 0.054 | 0.250 | 0.425 | 0.487 | 0.408 |
| EX | 0.060 | 0.209 | 0.239 | 0.150 | 0.300 | 0.596 | 0.728 | 0.649 |
| SE | 0.100 | 0.014 | 0.020 | 0.008 | 0.370 | 0.453 | 0.590 | 0.466 |
| OD | 0.050 | 0.016 | 0.016 | 0.111 | 0.510 | 0.963 | 0.964 | 0.996 |

## 5. Validation inference experiments on the clean models (`val_inference_variants_clean.csv`)

V0, V5, V6 (old-no-normalisation sliding, 1024-px tiled, multi-scale) were evaluated for OD and EX only and then dropped for run time; V1 = sliding, V2 = no ImageNet normalisation, V3 = direct 512 (chosen), V3b = no fundus mask, V3c = no CLAHE, V4 = direct 640.

| lesion | variant | n_val | threshold | val_dice_macro_tuned | val_dice_macro_at_0_5 | val_AUPR_pooled_binned | mean_seconds_per_image |
|---|---|---|---|---|---|---|---|
| OD | V0_old_nonorm_native512 | 11 | 0.050 | 0.023 | 0.002 | 0.035 | 31.249 |
| OD | V1_native512_norm(sliding) | 11 | 0.050 | 0.006 | 0.000 | 0.021 | 198.978 |
| OD | V2_direct512_nonorm | 11 | 0.870 | 0.960 | 0.957 | 0.991 | 2.680 |
| OD | V3_direct512_norm(direct) | 11 | 0.510 | 0.961 | 0.961 | 0.989 | 1.585 |
| OD | V3b_direct512_norm_nomask | 11 | 0.510 | 0.961 | 0.961 | 0.989 | 0.844 |
| OD | V3c_direct512_norm_noCLAHE | 11 | 0.740 | 0.960 | 0.959 | 0.987 | 0.621 |
| OD | V4_direct640_norm | 11 | 0.050 | 0.962 | 0.958 | 0.980 | 2.558 |
| OD | V5_tiled1024_norm | 11 | 0.050 | 0.875 | 0.801 | 0.842 | 8.149 |
| OD | V6_ms_direct512+tiled1024 | 11 | 0.260 | 0.961 | 0.936 | 0.989 | 4.463 |
| EX | V0_old_nonorm_native512 | 11 | 0.050 | 0.186 | 0.075 | 0.148 | 28.924 |
| EX | V1_native512_norm(sliding) | 11 | 0.060 | 0.262 | 0.188 | 0.218 | 52.291 |
| EX | V2_direct512_nonorm | 11 | 0.050 | 0.450 | 0.381 | 0.534 | 3.357 |
| EX | V3_direct512_norm(direct) | 11 | 0.300 | 0.662 | 0.651 | 0.749 | 1.529 |
| EX | V3b_direct512_norm_nomask | 11 | 0.300 | 0.662 | 0.651 | 0.749 | 0.557 |
| EX | V3c_direct512_norm_noCLAHE | 11 | 0.070 | 0.639 | 0.584 | 0.690 | 0.412 |
| EX | V4_direct640_norm | 11 | 0.220 | 0.657 | 0.633 | 0.755 | 2.853 |
| EX | V5_tiled1024_norm | 11 | 0.200 | 0.704 | 0.665 | 0.763 | 37.690 |
| EX | V6_ms_direct512+tiled1024 | 11 | 0.260 | 0.720 | 0.666 | 0.795 | 3.667 |
| SE | V1_native512_norm(sliding) | 4 | 0.100 | 0.018 | 0.001 | 0.006 | 99.539 |
| SE | V2_direct512_nonorm | 4 | 0.140 | 0.433 | 0.409 | 0.344 | 1.736 |
| SE | V3_direct512_norm(direct) | 4 | 0.370 | 0.553 | 0.538 | 0.562 | 1.318 |
| SE | V3b_direct512_norm_nomask | 4 | 0.390 | 0.551 | 0.538 | 0.520 | 1.188 |
| SE | V3c_direct512_norm_noCLAHE | 4 | 0.370 | 0.448 | 0.423 | 0.395 | 1.591 |
| SE | V4_direct640_norm | 4 | 0.370 | 0.428 | 0.414 | 0.360 | 1.390 |
| HE | V1_native512_norm(sliding) | 11 | 0.110 | 0.064 | 0.039 | 0.027 | 20.125 |
| HE | V2_direct512_nonorm | 11 | 0.050 | 0.194 | 0.112 | 0.195 | 0.608 |
| HE | V3_direct512_norm(direct) | 11 | 0.250 | 0.352 | 0.336 | 0.311 | 0.607 |
| HE | V3b_direct512_norm_nomask | 11 | 0.250 | 0.352 | 0.336 | 0.307 | 0.558 |
| HE | V3c_direct512_norm_noCLAHE | 11 | 0.090 | 0.215 | 0.142 | 0.150 | 0.576 |
| HE | V4_direct640_norm | 11 | 0.250 | 0.392 | 0.376 | 0.346 | 0.668 |
| MA | V1_native512_norm(sliding) | 11 | 0.050 | 0.008 | 0.005 | 0.001 | 19.735 |
| MA | V2_direct512_nonorm | 11 | 0.050 | 0.126 | 0.090 | 0.063 | 0.582 |
| MA | V3_direct512_norm(direct) | 11 | 0.100 | 0.279 | 0.254 | 0.159 | 0.586 |
| MA | V3b_direct512_norm_nomask | 11 | 0.100 | 0.279 | 0.254 | 0.159 | 0.541 |
| MA | V3c_direct512_norm_noCLAHE | 11 | 0.050 | 0.206 | 0.160 | 0.095 | 0.567 |
| MA | V4_direct640_norm | 11 | 0.310 | 0.331 | 0.324 | 0.215 | 0.639 |

## 6. Clinical quantification (test, direct inference)

**GT-OD scale, min component size 0.001 mm²** (`clinical_quantification_gtOD_min0.001mm2_clean.csv`)

| lesion | quantity | n | mae | rmse | icc_a1 | bias | loa_lower | loa_upper |
|---|---|---|---|---|---|---|---|---|
| MA | Area (mm^2) | 27 | 0.055 | 0.071 | 0.734 | -0.002 | -0.144 | 0.141 |
| MA | Component count | 27 | 13.852 | 18.405 | 0.617 | -8.222 | -41.111 | 24.666 |
| HE | Area (mm^2) | 27 | 0.627 | 1.669 | 0.695 | -0.185 | -3.498 | 3.129 |
| HE | Component count | 27 | 13.593 | 17.381 | 0.626 | 12.407 | -11.905 | 36.720 |
| EX | Area (mm^2) | 27 | 0.234 | 0.397 | 0.987 | -0.046 | -0.833 | 0.741 |
| EX | Component count | 27 | 54.852 | 79.162 | 0.708 | -54.630 | -169.057 | 59.798 |
| SE | Area (mm^2) | 14 | 0.199 | 0.276 | 0.780 | -0.079 | -0.617 | 0.460 |
| SE | Component count | 14 | 1.429 | 1.964 | 0.308 | 0.571 | -3.250 | 4.393 |

**GT-OD scale, no min-size filter** (`clinical_quantification_gtOD_min0mm2_clean.csv`)

| lesion | quantity | n | mae | rmse | icc_a1 | bias | loa_lower | loa_upper |
|---|---|---|---|---|---|---|---|---|
| MA | Area (mm^2) | 27 | 0.056 | 0.073 | 0.728 | -0.001 | -0.146 | 0.144 |
| MA | Component count | 27 | 15.556 | 19.778 | 0.606 | -5.333 | -43.374 | 32.707 |
| HE | Area (mm^2) | 27 | 0.627 | 1.669 | 0.695 | -0.184 | -3.497 | 3.130 |
| HE | Component count | 27 | 16.926 | 21.319 | 0.538 | 16.259 | -11.281 | 43.799 |
| EX | Area (mm^2) | 27 | 0.238 | 0.399 | 0.987 | -0.056 | -0.845 | 0.733 |
| EX | Component count | 27 | 63.259 | 94.193 | 0.681 | -62.593 | -203.181 | 77.996 |
| SE | Area (mm^2) | 14 | 0.198 | 0.275 | 0.782 | -0.078 | -0.615 | 0.460 |
| SE | Component count | 14 | 5.714 | 7.801 | 0.210 | 5.571 | -5.535 | 16.678 |

**GT-OD and predicted-OD scale, min 0.001 mm²** (`clinical_quantification_gtOD_and_predOD_min0.001mm2_clean.csv`)

| lesion | quantity | scale_source | n | mae | rmse | icc_a1 | bias | loa_lower | loa_upper |
|---|---|---|---|---|---|---|---|---|---|
| MA | Area (mm^2) | GT-OD scale | 27 | 0.055 | 0.071 | 0.734 | -0.002 | -0.144 | 0.141 |
| MA | Area (mm^2) | predicted-OD scale | 27 | 0.058 | 0.078 | 0.716 | -0.002 | -0.157 | 0.153 |
| MA | Component count | GT-OD scale | 27 | 13.852 | 18.405 | 0.617 | -8.222 | -41.111 | 24.666 |
| MA | Component count | predicted-OD scale | 27 | 13.815 | 18.402 | 0.620 | -8.259 | -41.104 | 24.585 |
| HE | Area (mm^2) | GT-OD scale | 27 | 0.627 | 1.669 | 0.695 | -0.185 | -3.498 | 3.129 |
| HE | Area (mm^2) | predicted-OD scale | 27 | 0.641 | 1.711 | 0.698 | -0.194 | -3.589 | 3.201 |
| HE | Component count | GT-OD scale | 27 | 13.593 | 17.381 | 0.626 | 12.407 | -11.905 | 36.720 |
| HE | Component count | predicted-OD scale | 27 | 13.778 | 17.575 | 0.622 | 12.593 | -11.895 | 37.081 |
| EX | Area (mm^2) | GT-OD scale | 27 | 0.234 | 0.397 | 0.987 | -0.046 | -0.833 | 0.741 |
| EX | Area (mm^2) | predicted-OD scale | 27 | 0.241 | 0.410 | 0.988 | -0.055 | -0.866 | 0.756 |
| EX | Component count | GT-OD scale | 27 | 54.852 | 79.162 | 0.708 | -54.630 | -169.057 | 59.798 |
| EX | Component count | predicted-OD scale | 27 | 55.481 | 80.568 | 0.703 | -55.259 | -172.366 | 61.848 |
| SE | Area (mm^2) | GT-OD scale | 14 | 0.199 | 0.276 | 0.780 | -0.079 | -0.617 | 0.460 |
| SE | Area (mm^2) | predicted-OD scale | 14 | 0.201 | 0.276 | 0.780 | -0.079 | -0.616 | 0.457 |
| SE | Component count | GT-OD scale | 14 | 1.429 | 1.964 | 0.308 | 0.571 | -3.250 | 4.393 |
| SE | Component count | predicted-OD scale | 14 | 1.429 | 1.964 | 0.308 | 0.571 | -3.250 | 4.393 |

**GT-OD and predicted-OD scale, no min-size filter** (`clinical_quantification_gtOD_and_predOD_min0mm2_clean.csv`)

| lesion | quantity | scale_source | n | mae | rmse | icc_a1 | bias | loa_lower | loa_upper |
|---|---|---|---|---|---|---|---|---|---|
| MA | Area (mm^2) | GT-OD scale | 27 | 0.056 | 0.073 | 0.728 | -0.001 | -0.146 | 0.144 |
| MA | Area (mm^2) | predicted-OD scale | 27 | 0.059 | 0.079 | 0.710 | -0.002 | -0.160 | 0.156 |
| MA | Component count | GT-OD scale | 27 | 15.556 | 19.778 | 0.606 | -5.333 | -43.374 | 32.707 |
| MA | Component count | predicted-OD scale | 27 | 15.556 | 19.778 | 0.606 | -5.333 | -43.374 | 32.707 |
| HE | Area (mm^2) | GT-OD scale | 27 | 0.627 | 1.669 | 0.695 | -0.184 | -3.497 | 3.130 |
| HE | Area (mm^2) | predicted-OD scale | 27 | 0.641 | 1.711 | 0.698 | -0.193 | -3.588 | 3.202 |
| HE | Component count | GT-OD scale | 27 | 16.926 | 21.319 | 0.538 | 16.259 | -11.281 | 43.799 |
| HE | Component count | predicted-OD scale | 27 | 16.926 | 21.319 | 0.538 | 16.259 | -11.281 | 43.799 |
| EX | Area (mm^2) | GT-OD scale | 27 | 0.238 | 0.399 | 0.987 | -0.056 | -0.845 | 0.733 |
| EX | Area (mm^2) | predicted-OD scale | 27 | 0.245 | 0.412 | 0.988 | -0.064 | -0.876 | 0.748 |
| EX | Component count | GT-OD scale | 27 | 63.259 | 94.193 | 0.681 | -62.593 | -203.181 | 77.996 |
| EX | Component count | predicted-OD scale | 27 | 63.259 | 94.193 | 0.681 | -62.593 | -203.181 | 77.996 |
| SE | Area (mm^2) | GT-OD scale | 14 | 0.198 | 0.275 | 0.782 | -0.078 | -0.615 | 0.460 |
| SE | Area (mm^2) | predicted-OD scale | 14 | 0.201 | 0.275 | 0.781 | -0.078 | -0.614 | 0.457 |
| SE | Component count | GT-OD scale | 14 | 5.714 | 7.801 | 0.210 | 5.571 | -5.535 | 16.678 |
| SE | Component count | predicted-OD scale | 14 | 5.714 | 7.801 | 0.210 | 5.571 | -5.535 | 16.678 |

Bootstrap 95% CIs (2000 resamples, seed 42; `bootstrap_ci_min0.001mm2_clean.csv`):

| metric | n | estimate | ci_lo | ci_hi |
|---|---|---|---|---|
| Dice macro MA | 27 | 0.346 | 0.311 | 0.382 |
| Dice macro HE | 27 | 0.425 | 0.358 | 0.487 |
| Dice macro EX | 27 | 0.596 | 0.526 | 0.659 |
| Dice macro SE | 14 | 0.453 | 0.307 | 0.584 |
| Dice macro OD | 27 | 0.963 | 0.953 | 0.970 |
| ICC(A,1) area MA [GT-OD scale] | 27 | 0.734 | 0.453 | 0.876 |
| ICC(A,1) count MA [GT-OD scale] | 27 | 0.617 | 0.343 | 0.788 |
| ICC(A,1) area HE [GT-OD scale] | 27 | 0.695 | 0.600 | 0.964 |
| ICC(A,1) count HE [GT-OD scale] | 27 | 0.626 | 0.422 | 0.741 |
| ICC(A,1) area EX [GT-OD scale] | 27 | 0.987 | 0.962 | 0.994 |
| ICC(A,1) count EX [GT-OD scale] | 27 | 0.708 | 0.556 | 0.817 |
| ICC(A,1) area SE [GT-OD scale] | 14 | 0.780 | 0.602 | 0.889 |
| ICC(A,1) count SE [GT-OD scale] | 14 | 0.308 | -0.120 | 0.737 |
| ICC(A,1) area MA [pred-OD scale] | 27 | 0.716 | 0.429 | 0.882 |
| ICC(A,1) count MA [pred-OD scale] | 27 | 0.620 | 0.328 | 0.791 |
| ICC(A,1) area HE [pred-OD scale] | 27 | 0.698 | 0.604 | 0.965 |
| ICC(A,1) count HE [pred-OD scale] | 27 | 0.622 | 0.420 | 0.748 |
| ICC(A,1) area EX [pred-OD scale] | 27 | 0.988 | 0.964 | 0.995 |
| ICC(A,1) count EX [pred-OD scale] | 27 | 0.703 | 0.550 | 0.819 |
| ICC(A,1) area SE [pred-OD scale] | 14 | 0.780 | 0.614 | 0.892 |
| ICC(A,1) count SE [pred-OD scale] | 14 | 0.308 | -0.087 | 0.715 |

OD Jaccard (`od_jaccard_clean.csv`):

| jaccard_macro_mean | jaccard_macro_sd | jaccard_pooled | dice_macro | n |
|---|---|---|---|---|
| 0.929 | 0.041 | 0.930 | 0.963 | 27.000 |

OD scale error (`od_scale_error_summary_clean.csv`):

| quantity | mean | std | median | min | max |
|---|---|---|---|---|---|
| od_diam_gt_px | 517.005 | 44.546 | 514.895 | 434.640 | 600.208 |
| od_diam_pred_px | 510.844 | 44.228 | 513.235 | 431.926 | 579.193 |
| diam_err_pct | -1.148 | 3.263 | -1.278 | -10.534 | 8.543 |
| scale_err_pct | 1.268 | 3.360 | 1.295 | -7.871 | 11.775 |
| area_factor_pct | 2.660 | 6.854 | 2.606 | -15.122 | 24.936 |

## 7. Component analysis, Spearman, class imbalance, timing

`component_analysis_summary_clean.csv`:

| lesion | n | gt_comp_per_img | pred_comp_per_img | gt_mean_comp_px | pred_mean_comp_px | gt_total_px | pred_total_px | pooled_gt_mean_comp_px | pooled_pred_mean_comp_px |
|---|---|---|---|---|---|---|---|---|---|
| EX | 27 | 152.444 | 89.852 | 843.966 | 1117.089 | 3577920 | 3461445 | 869.271 | 1426.812 |
| HE | 27 | 19.815 | 36.074 | 5523.339 | 2726.069 | 3516519 | 3074119 | 6572.933 | 3156.180 |
| MA | 27 | 40.185 | 34.852 | 333.871 | 329.680 | 323896 | 318659 | 298.522 | 338.639 |
| SE | 14 | 2.714 | 8.286 | 14907.107 | 4420.008 | 595892 | 490683 | 15681.368 | 4230.026 |

`spearman_dice_vs_gt_area_clean.csv`:

| lesion | n | spearman_rho_dice_vs_gt_area | p_value |
|---|---|---|---|
| MA | 27 | 0.129 | 0.522 |
| HE | 27 | 0.587 | 0.001 |
| EX | 27 | 0.684 | 0.000 |
| SE | 14 | 0.477 | 0.085 |

`class_imbalance_clean.csv`:

| split | lesion | images_with_gt | lesion_pixels | components | mean_component_px | lesion_fraction_of_retina_pct |
|---|---|---|---|---|---|---|
| train | MA | 43 | 569177 | 2016 | 282.330 | 0.156 |
| train | HE | 42 | 5705028 | 1138 | 5013.206 | 1.605 |
| train | EX | 43 | 4269860 | 6110 | 698.831 | 1.174 |
| train | SE | 22 | 1069685 | 98 | 10915.153 | 0.579 |
| val | MA | 11 | 135786 | 396 | 342.894 | 0.147 |
| val | HE | 11 | 795457 | 227 | 3504.216 | 0.861 |
| val | EX | 11 | 1049664 | 1416 | 741.288 | 1.136 |
| val | SE | 4 | 179356 | 14 | 12811.143 | 0.534 |
| test | MA | 27 | 323896 | 1085 | 298.522 | 0.141 |
| test | HE | 27 | 3516519 | 535 | 6572.933 | 1.531 |
| test | EX | 27 | 3577920 | 4116 | 869.271 | 1.558 |
| test | SE | 14 | 595892 | 38 | 15681.368 | 0.506 |

`timing_clean.csv` (10 test images, 5 specialists, direct inference):

| device | torch | n_images | mean_total_s_5_specialists | median | sd | min | max |
|---|---|---|---|---|---|---|---|
| mps | 2.15.0 | 10 | 1.249 | 1.224 | 0.060 | 1.205 | 1.406 |
| cpu | 2.15.0 | 10 | 14.861 | 14.233 | 1.532 | 13.450 | 17.843 |

## 8. Fovea heuristic with the new predicted OD (`fovea_validation_v3_*_clean.csv`; 9 matched test images, 8 for validation)

| cohort | od_source | metric | n | mean | median | sd | max |
|---|---|---|---|---|---|---|---|
| test | gt | error_px | 9 | 144.880 | 147.113 | 40.364 | 208.104 |
| test | gt | error_DD | 9 | 0.289 | 0.312 | 0.078 | 0.388 |
| test | gt | error_mm | 9 | 0.521 | 0.562 | 0.141 | 0.699 |
| test | gt | n_fail_gt_1DD | 9 | 0.000 | n/a | n/a | n/a |
| test | gt | n_fail_gt_0.5DD | 9 | 0.000 | n/a | n/a | n/a |
| test | gt | laterality_rule_accuracy | 9 | 1.000 | n/a | n/a | n/a |
| test | pred | error_px | 9 | 151.435 | 158.618 | 46.422 | 210.404 |
| test | pred | error_DD | 9 | 0.307 | 0.331 | 0.096 | 0.442 |
| test | pred | error_mm | 9 | 0.552 | 0.596 | 0.173 | 0.796 |
| test | pred | n_fail_gt_1DD | 9 | 0.000 | n/a | n/a | n/a |
| test | pred | n_fail_gt_0.5DD | 9 | 0.000 | n/a | n/a | n/a |
| test | pred | laterality_rule_accuracy | 9 | 1.000 | n/a | n/a | n/a |

Fraction of predicted components whose zone changes when the heuristic fovea replaces the true fovea (predicted OD, predicted masks):

| scheme | lesion | n_images | n_components | frac_components_changed | frac_area_changed |
|---|---|---|---|---|---|
| dd | EX | 9 | 628 | 0.137 | 0.129 |
| dd | HE | 9 | 286 | 0.192 | 0.158 |
| dd | MA | 9 | 308 | 0.185 | 0.203 |
| dd | SE | 8 | 36 | 0.139 | 0.134 |
| etdrs | EX | 9 | 628 | 0.237 | 0.478 |
| etdrs | HE | 9 | 286 | 0.101 | 0.127 |
| etdrs | MA | 9 | 308 | 0.159 | 0.164 |
| etdrs | SE | 8 | 36 | 0.056 | 0.028 |

## 9. Seed spread, EX and SE (seed 42 vs seed 7; `seed_spread_clean.csv`, `validation_thresholds_seed7_clean.csv`, `seed7_test_per_image.csv`)

Each seed-7 model has its own validation-tuned threshold and one test pass (first access in the test access log). Range = absolute difference between the two seeds.

| lesion | n_test_images | val_dice_seed42 | val_dice_seed7 | val_dice_mean | val_dice_range | test_dice_seed42 | test_dice_seed7 | test_dice_mean | test_dice_range | threshold_seed42 | threshold_seed7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| EX | 27 | 0.662 | 0.618 | 0.640 | 0.045 | 0.596 | 0.578 | 0.587 | 0.018 | 0.300 | 0.120 |
| SE | 14 | 0.553 | 0.540 | 0.547 | 0.013 | 0.453 | 0.508 | 0.480 | 0.055 | 0.370 | 0.050 |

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

## 11. Claims and their status

| Statement | Status | Evidence |
|---|---|---|
| The clean models were trained only on the 43 train images and the test folder was opened only after thresholds were frozen | VERIFIED | `test_access_log.csv`; `test_folder_accessed=False` in every training config; split hash identical in all runs |
| Direct 512 inference beats sliding-window inference for every lesion on the validation and test sets | VERIFIED | `direct_vs_sliding_val_clean.csv`, `direct_vs_sliding_test_clean.csv` |
| Using the predicted instead of the annotated OD for the mm² scale changes area ICC(A,1) by less than 0.02 for every lesion | VERIFIED | max |ΔICC| = 0.0177 (`clinical_quantification_gtOD_and_predOD_min0.001mm2_clean.csv`) |
| The 2.5 DD fovea heuristic with the predicted OD is within 0.05 DD (mean error) of the annotated-OD result | VERIFIED | mean error 0.307 DD (pred OD) vs 0.289 DD (GT OD), 9 test images |
| EX ablation 'dice_only' changes validation Dice relative to the clean baseline | VERIFIED | val Δ = +0.044, paired-bootstrap 95% CI [+0.020, +0.078] (`ablation_summary.csv`); labelled by the rule: |delta| larger than the seed-to-seed range of baseline and variant (n_seeds=2), or bootstrap CI excluding 0 when n_seeds=1 |
| EX ablation 'no_clahe' changes validation Dice relative to the clean baseline | UNDETERMINED | val Δ = -0.003, paired-bootstrap 95% CI [-0.026, +0.030] (`ablation_summary.csv`); not labelled significant: |delta| is not larger than the seed-to-seed range of baseline and variant (the bootstrap CI shown can still exclude 0) |
| EX ablation 'no_pretrain' changes validation Dice relative to the clean baseline | VERIFIED | val Δ = -0.269, paired-bootstrap 95% CI [-0.325, -0.220] (`ablation_summary.csv`); labelled by the rule: |delta| larger than the seed-to-seed range of baseline and variant (n_seeds=2), or bootstrap CI excluding 0 when n_seeds=1 |
| EX ablation 'pos_sampling' changes validation Dice relative to the clean baseline | UNDETERMINED | val Δ = +0.023, paired-bootstrap 95% CI [+0.006, +0.043] (`ablation_summary.csv`); not labelled significant: |delta| is not larger than the seed-to-seed range of baseline and variant (the bootstrap CI shown can still exclude 0) |
| SE results are reliable | UNDETERMINED | only 14 test images and 4 validation images have SE masks (`test_metrics_clean_direct.csv`, `validation_thresholds_clean.csv`) |

## 12. Deviations and limitations

- Reconstructed recipe (config values recovered from the configuration embedded in the earlier checkpoints of this project; optimizer betas/eps and the `steps per epoch` convention inferred); not the original script.
- Micro-batch 2 with gradient accumulation instead of one pass at batch 4 (MPS memory); effective batch as recorded.
- Validation Dice used for early stopping is computed at training resolution; thresholds are tuned at full resolution afterwards.
- SE: 22 train / 4 validation images with masks; HM: one train image without mask skipped.
- MA and HM were trained at 640 px; 640 vs 512 direct inference was compared on validation and chosen there (`validation_thresholds_clean.csv`).
- Sliding-window test pass (if present) is a second test pass of the same final models, using sliding thresholds tuned on validation beforehand.
- Validation variants V0/V5/V6 were dropped after OD and EX because sliding inference took about 5 times longer than at the start on this machine.
- Timing was measured on the same machine as training; see `timing_clean.csv` for conditions.
- UI screenshots were taken with the app's default configuration: the released clean models, the validated thresholds and the per-lesion input sizes (MA and HE at 640 px, the others at 512 px).
- Model weights are not stored in git; the five released checkpoints are attached to the GitHub release and verified by `checkpoints/SHA256SUMS` (`python scripts/download_weights.py`). Training outputs of the other runs (seed 7, ablation) are not released; their metrics and per-epoch logs are.
