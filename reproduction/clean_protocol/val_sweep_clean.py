"""Threshold calibration for the CLEAN models on the 11 VALIDATION images only (official TRAIN folder; the test folder is never opened).
Same procedure as evaluation/calibrate_thresholds.py: direct inference through evaluation/infer.full_probs (ROI crop -> CLAHE -> model ->
restore -> fundus mask), 1000-bin pos/neg histograms, grid 0.05..0.95 step .01, maximise macro-mean Dice over val images with GT, ties -> closest to 0.5.
For MA/HE (trained at 640) both 512 and 640 direct sizes are scored; the size is chosen on validation Dice only. Writes thresholds_clean.json."""
import sys, json, time, numpy as np, torch
from pathlib import Path
import clean_common as K
C = K.C; CP = K.CP
C.CHECKPOINT_ROOT = CP / "ckpt_best"
import infer as I
man = json.load(open(CP / "split_manifest.json")); val = man["val"]; assert len(val) == 11
dev = C.get_device(); GRID = np.round(np.arange(0.05, 0.951, 0.01), 2); NB = 1000
out = {"direct": {}}; log = {}
for L in ("OD", "EX", "SE", "HE", "MA"):
    model = C.load_specialist(L, dev); sizes = [512] + ([640] if L in ("MA", "HE") else []); res = {}
    for S in sizes:
        d = np.zeros(len(GRID)); n = 0; hp_all = np.zeros(NB); hn_all = np.zeros(NB)
        for i in val:
            rgb = C.load_rgb(C.image_path(i, "train")); gt = C.load_ground_truth(i, L, "train", rgb.shape[:2])
            if gt is None: continue
            p = I.full_probs(model, rgb, dev, [("direct", S)], True, True, True); g = gt.astype(bool)
            hp = np.histogram(p[g], bins=NB, range=(0, 1))[0].astype(float); hn = np.histogram(p[~g], bins=NB, range=(0, 1))[0].astype(float)
            P = hp.sum(); hp_all += hp; hn_all += hn; n += 1
            for j, t in enumerate(GRID):
                k = int(round(t * 1000)); tp = hp[k:].sum(); fp = hn[k:].sum(); fn = P - tp
                d[j] += 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        d /= n; best = np.flatnonzero(d >= d.max() - 1e-12); j = min(best, key=lambda a: abs(GRID[a] - 0.5))
        tp_ = np.cumsum(hp_all[::-1])[::-1]; fp_ = np.cumsum(hn_all[::-1])[::-1]; pr = tp_ / np.maximum(tp_ + fp_, 1); rc = tp_ / hp_all.sum()
        aupr = float(np.sum((rc[:-1] - rc[1:]) * pr[:-1]) + rc[-1] * pr[-1])
        res[S] = {"threshold": float(GRID[j]), "val_macro_dice_at_threshold": float(d[j]), "val_macro_dice_at_0.5": float(d[int(round((0.5 - 0.05) / 0.01))]), "val_pooled_AUPR_binned": aupr, "n_val_images": n}
        print(L, S, res[S], flush=True)
    S = max(res, key=lambda s: (res[s]["val_macro_dice_at_threshold"], s == 512))
    out["direct"][L] = dict(res[S], inference_size=S, candidates={str(k): v for k, v in res.items()}, source_checkpoint=str((CP / "ckpt_best" / C.LESIONS[L]["checkpoint"]).resolve().name))
    del model
out["meta"] = dict(split_sha256=man["sha256"], tuned_on="11 validation images only", test_folder_opened=False, written=time.strftime("%Y-%m-%dT%H:%M:%S"),
                   note="sliding-window mode not calibrated in this file (direct inference is the headline mode; sliding-window results are reported separately in results/tables)")
json.dump(out, open(CP / "thresholds_clean.json", "w"), indent=1); print("saved thresholds_clean.json")
