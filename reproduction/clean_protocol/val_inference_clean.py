"""Validation-only inference experiments on the CLEAN models (11 val images, official TRAIN folder; test never opened): same variants as results/val_sweep.py
(+ a no-CLAHE variant), thresholds tuned per variant (grid .05-.95, ties -> closest to .5). V1 = sliding (native 512/256 tiles), V3 = direct 512.
Writes tables/val_inference_variants_clean.csv, val_hist_clean.json (raw per-image histograms, for later re-analysis) and thresholds_sliding_clean.json.
usage (repo root): python .../val_inference_clean.py"""
import sys, json, time, numpy as np, pandas as pd
import clean_common as K
C = K.C; CP = K.CP; C.CHECKPOINT_ROOT = CP / "ckpt_best"
import infer as I
import functools, infer as _I; _I._run = functools.partial(_I._run, bs=1)  # tile batch 1: lower peak memory on this machine, identical outputs (eval mode)
V = { "V1_native512_norm(sliding)": dict(modes=[("native", 0)], norm=True, mask=True, clahe=True),
 "V2_direct512_nonorm": dict(modes=[("direct", 512)], norm=False, mask=True, clahe=True),
 "V3_direct512_norm(direct)": dict(modes=[("direct", 512)], norm=True, mask=True, clahe=True),
 "V3b_direct512_norm_nomask": dict(modes=[("direct", 512)], norm=True, mask=False, clahe=True),
 "V3c_direct512_norm_noCLAHE": dict(modes=[("direct", 512)], norm=True, mask=True, clahe=False),
 "V4_direct640_norm": dict(modes=[("direct", 640)], norm=True, mask=True, clahe=True)}

val = json.load(open(CP / "split_manifest.json"))["val"]; dev = C.get_device(); GRID = np.round(np.arange(0.05, 0.951, 0.01), 2); NB = 1000
import gc, os, torch
HF = CP / "results_clean/val_hist_clean.json"; H = json.load(open(HF)) if HF.exists() else {}; rows = []
for L in ("OD", "EX", "SE", "HE", "MA"):
    if L in H and all(len(H[L].get(vn, {})) >= (4 if L == "SE" else 11) for vn in V): print("resume: skip", L); continue
    m = C.load_specialist(L, dev); H[L] = {vn: {} for vn in V}
    for i in val:
        rgb = C.load_rgb(C.image_path(i, "train")); gt = C.load_ground_truth(i, L, "train", rgb.shape[:2])
        if gt is None: continue
        g = gt.astype(bool)
        for vn, v in V.items():
            t0 = time.time(); p = I.full_probs(m, rgb, dev, v["modes"], v["norm"], v["clahe"], v["mask"])
            H[L][vn][i] = dict(hp=np.histogram(p[g], bins=NB, range=(0, 1))[0].tolist(), hn=np.histogram(p[~g], bins=NB, range=(0, 1))[0].tolist(), sec=time.time() - t0); print(L, i, vn, "%.1fs" % (time.time() - t0), flush=True)
            del p; gc.collect(); torch.mps.empty_cache() if dev.type == "mps" else None
    del m
    json.dump(H, open(CP / "results_clean/val_hist_clean.json", "w"))
sl = {"sliding": {}}
for L, vs in H.items():
    for vn, ims in vs.items():
        d = np.zeros(len(GRID))
        for r in ims.values():
            hp, hn = np.array(r["hp"], float), np.array(r["hn"], float); P = hp.sum()
            for j, t in enumerate(GRID):
                k = int(round(t * 1000)); tp = hp[k:].sum(); fp = hn[k:].sum(); fn = P - tp; d[j] += 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        d /= len(ims); best = np.flatnonzero(d >= d.max() - 1e-12); j = min(best, key=lambda a: abs(GRID[a] - 0.5))
        HP = sum(np.array(r["hp"], float) for r in ims.values()); HN = sum(np.array(r["hn"], float) for r in ims.values()); tp_ = np.cumsum(HP[::-1])[::-1]; fp_ = np.cumsum(HN[::-1])[::-1]; pr = tp_ / np.maximum(tp_ + fp_, 1); rc = tp_ / HP.sum()
        rows.append(dict(lesion=L, variant=vn, n_val=len(ims), threshold=float(GRID[j]), val_dice_macro_tuned=float(d[j]), val_dice_macro_at_0_5=float(d[45]), val_AUPR_pooled_binned=float(np.sum((rc[:-1] - rc[1:]) * pr[:-1]) + rc[-1] * pr[-1]), mean_seconds_per_image=float(np.mean([r["sec"] for r in ims.values()]))))
        if vn.startswith("V1_"): sl["sliding"][L] = {"threshold": float(GRID[j]), "val_macro_dice_at_threshold": float(d[j])}
pd.DataFrame(rows).to_csv(CP / "results_clean/tables/val_inference_variants_clean.csv", index=False); json.dump(sl, open(CP / "thresholds_sliding_clean.json", "w"), indent=1)
print(pd.DataFrame(rows).round(3).to_string())
