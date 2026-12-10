"""Seed-7 spread for EX and SE (clean recipe, same split). Same procedure as the seed-42 models:
`val`  : threshold tuned on the 11 validation images only (direct 512, 1000-bin histograms, grid .05-.95 step .01, ties -> closest to 0.5);
         writes thresholds_seed7_clean.json (frozen BEFORE any test access).
`test` : ONE pass over the 27 official test images (images with GT for the lesion) per model, using that threshold; writes
         seed7_test_per_image.csv, seed7_test_metrics.csv, seed_spread_clean.csv and logs/TEST_ACCESS_seed7.json. Refuses to run twice.
usage (repo root): .venv/bin/python reproduction/clean_protocol/seed7_eval.py val|test"""
import sys, json, time, os, numpy as np, pandas as pd, torch
from pathlib import Path
import clean_common as K
C = K.C; CP = K.CP
S7 = CP / "ckpt_best_s7"; S7.mkdir(exist_ok=True)
for L, src in (("EX", "EX_clean_s7.pt"), ("SE", "SE_clean_s7.pt")):
    dst = S7 / C.LESIONS[L]["checkpoint"]
    if not dst.exists(): dst.symlink_to(Path("..") / "ckpt" / src)
C.CHECKPOINT_ROOT = S7
import infer as I
import functools; I._run = functools.partial(I._run, bs=1)
mode = sys.argv[1]; dev = C.get_device(); GRID = np.round(np.arange(0.05, 0.951, 0.01), 2); NB = 1000
tf = CP / "thresholds_seed7_clean.json"; man = json.load(open(CP / "split_manifest.json"))
if mode == "val":
    out = {"direct": {}}
    for L in ("EX", "SE"):
        model = C.load_specialist(L, dev); d = np.zeros(len(GRID)); n = 0; hp_all = np.zeros(NB); hn_all = np.zeros(NB)
        for i in man["val"]:
            rgb = C.load_rgb(C.image_path(i, "train")); gt = C.load_ground_truth(i, L, "train", rgb.shape[:2])
            if gt is None: continue
            p = I.full_probs(model, rgb, dev, [("direct", 512)], True, True, True); g = gt.astype(bool)
            hp = np.histogram(p[g], bins=NB, range=(0, 1))[0].astype(float); hn = np.histogram(p[~g], bins=NB, range=(0, 1))[0].astype(float)
            P = hp.sum(); n += 1
            for j, t in enumerate(GRID):
                k = int(round(t * 1000)); tp = hp[k:].sum(); fp = hn[k:].sum(); fn = P - tp
                d[j] += 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        d /= n; best = np.flatnonzero(d >= d.max() - 1e-12); j = min(best, key=lambda a: abs(GRID[a] - 0.5))
        out["direct"][L] = {"threshold": float(GRID[j]), "val_macro_dice_at_threshold": float(d[j]), "val_macro_dice_at_0.5": float(d[int(round((0.5 - 0.05) / 0.01))]),
                                "n_val_images": n, "inference_size": 512, "source_checkpoint": os.path.realpath(S7 / C.LESIONS[L]["checkpoint"])}
        print(L, out["direct"][L], flush=True); del model
    out["meta"] = dict(split_sha256=man["sha256"], tuned_on="11 validation images only", test_folder_opened=False, written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    json.dump(out, open(tf, "w"), indent=1); print("saved", tf.name)
else:
    assert tf.exists(), "thresholds_seed7_clean.json must exist before any test access"
    marker = CP / "logs" / "TEST_ACCESS_seed7.json"; assert not marker.exists(), "seed-7 test pass already done"
    thr = json.load(open(tf)); ids = sorted(p.stem for p in (C.IMAGE_ROOT / "b. Testing Set").glob("*.jpg")); assert len(ids) == 27
    marker.write_text(json.dumps(dict(first_test_access=time.strftime("%Y-%m-%dT%H:%M:%S"), thresholds_frozen_mtime=tf.stat().st_mtime, split_sha256=man["sha256"],
                                      checkpoints={L: os.path.realpath(S7 / C.LESIONS[L]["checkpoint"]) for L in ("EX", "SE")})))
    per = []; rows = []
    for L in ("EX", "SE"):
        model = C.load_specialist(L, dev); t = thr["direct"][L]["threshold"]; ds = []
        for i in ids:
            rgb = C.load_rgb(C.image_path(i, "test")); gt = C.load_ground_truth(i, L, "test", rgb.shape[:2])
            if gt is None: continue
            p = I.full_probs(model, rgb, dev, [("direct", 512)], True, True, True); r = C.pixel_metrics(gt, p, t, compute_aupr=False)
            ds.append(r["Dice"]); per.append(dict(lesion=L, seed=7, threshold=t, image=i, Dice=r["Dice"], tp=r["tp"], fp=r["fp"], fn=r["fn"])); print(L, i, round(r["Dice"], 3), flush=True)
        rows.append(dict(lesion=L, seed=7, threshold=t, n=len(ds), Dice_macro_mean=float(np.mean(ds)), Dice_macro_sd=float(np.std(ds, ddof=1)))); del model
    pd.DataFrame(per).to_csv(CP / "seed7_test_per_image.csv", index=False); m7 = pd.DataFrame(rows); m7.to_csv(CP / "seed7_test_metrics.csv", index=False)
    t42 = json.load(open(CP / "thresholds_clean.json"))["direct"]; tm = pd.read_csv(CP / "results_clean/results/official_test_metrics.csv")
    sp = []
    for L in ("EX", "SE"):
        r42 = tm[(tm.lesion == L) & (tm["mode"] == "direct") & (tm.threshold_name == "val_tuned")].iloc[0]; r7 = m7[m7.lesion == L].iloc[0]
        v42 = t42[L]["val_macro_dice_at_threshold"]; v7 = thr["direct"][L]["val_macro_dice_at_threshold"]
        sp.append(dict(lesion=L, n_test_images=int(r7.n), val_dice_seed42=v42, val_dice_seed7=v7, val_dice_mean=(v42 + v7) / 2, val_dice_range=abs(v42 - v7),
                       test_dice_seed42=r42.Dice_macro_mean, test_dice_seed7=r7.Dice_macro_mean, test_dice_mean=(r42.Dice_macro_mean + r7.Dice_macro_mean) / 2,
                       test_dice_range=abs(r42.Dice_macro_mean - r7.Dice_macro_mean), threshold_seed42=t42[L]["threshold"], threshold_seed7=thr["direct"][L]["threshold"]))
    pd.DataFrame(sp).to_csv(CP / "seed_spread_clean.csv", index=False); print(pd.DataFrame(sp).round(3).to_string())
