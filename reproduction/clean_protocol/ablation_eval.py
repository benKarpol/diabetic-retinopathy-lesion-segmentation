"""EX ablation evaluation. `val`: threshold tuned per run on the 11 validation images (same grid/tie rule as val_sweep_clean.py), writes ablation_val_results.csv + val_per_image.csv.
`test`: ONE pass over the 27 test images per final model, using that run's validation threshold; refuses if validation results/thresholds are missing or a run already has a test marker.
usage (repo root): python .../ablation_eval.py val|test"""
import sys, json, time, csv, numpy as np, pandas as pd, torch, glob
from pathlib import Path
import clean_common as K
C = K.C; CP = K.CP; AB = CP / "ablation"
import infer as I
mode = sys.argv[1]; dev = C.get_device(); GRID = np.round(np.arange(0.05, 0.951, 0.01), 2); NB = 1000
runs = sorted(Path(p).stem for p in glob.glob(str(AB / "ckpt/EX_*_s*.pt")) if not p.endswith("_last.pt") and "sanity" not in p)
man = json.load(open(CP / "split_manifest.json")); val = man["val"]
def load(run):
    ck = torch.load(AB / "ckpt" / f"{run}.pt", map_location="cpu", weights_only=False)
    from core.model import build_winning_model
    m = build_winning_model("EX", encoder_weights=None, model_config=ck["config"]["model"]); m.load_state_dict({k.removeprefix("module."): v for k, v in ck["model_state_dict"].items()}); m.to(dev).eval(); return m, ck
def probs(m, rgb, run): return I.full_probs(type("X", (), {"model": m})(), rgb, dev, [("direct", 512)], True, "no_clahe" not in run, True)
sys.path.insert(0, str(C.TRAINING_ROOT)); sys.path.insert(0, str(C.PROJECT_ROOT))
if mode == "val":
    rows = []; per = []
    done = pd.read_csv(AB / "ablation_val_results.csv") if (AB / "ablation_val_results.csv").exists() else pd.DataFrame()
    for run in runs:
        variant, seed = run[3:].rsplit("_s", 1)
        if len(done) and run in set(done.get("run_seed", [])): continue
        m, ck = load(run); d = np.zeros(len(GRID)); pi = []; hps = []; hns = []
        for i in val:
            rgb = C.load_rgb(C.image_path(i, "train")); gt = C.load_ground_truth(i, "EX", "train", rgb.shape[:2])
            if gt is None: continue
            p = probs(m, rgb, run); g = gt.astype(bool)
            hp = np.histogram(p[g], bins=NB, range=(0, 1))[0].astype(float); hn = np.histogram(p[~g], bins=NB, range=(0, 1))[0].astype(float); hps.append(hp); hns.append(hn)
        for hp, hn in zip(hps, hns):
            P = hp.sum()
            for j, t in enumerate(GRID):
                k = int(round(t * 1000)); tp = hp[k:].sum(); fp = hn[k:].sum(); fn = P - tp; d[j] += 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
        d /= len(hps); best = np.flatnonzero(d >= d.max() - 1e-12); j = min(best, key=lambda a: abs(GRID[a] - 0.5)); thr = float(GRID[j]); k = int(round(thr * 1000))
        for i, hp, hn in zip([v for v in val], hps, hns):
            tp = hp[k:].sum(); fp = hn[k:].sum(); fn = hp.sum() - tp; per.append(dict(run_seed=run, run=variant, seed=int(seed), image=i, dice=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0))
        HP = sum(hps); HN = sum(hns); tp_ = np.cumsum(HP[::-1])[::-1]; fp_ = np.cumsum(HN[::-1])[::-1]; pr = tp_ / np.maximum(tp_ + fp_, 1); rc = tp_ / HP.sum()
        rows.append(dict(run_seed=run, run=variant, seed=int(seed), best_epoch=ck["epoch"], epochs_run=int(pd.read_csv(AB / "logs" / f"{run}.csv").epoch.max()), val_dice_macro=float(d[j]), val_dice_at_0_5=float(d[int(round((0.5 - 0.05) / 0.01))]),
            threshold=thr, val_AUPR_binned=float(np.sum((rc[:-1] - rc[1:]) * pr[:-1]) + rc[-1] * pr[-1]), n_val=len(hps), train_val_dice_at_best_epoch_0_5=ck["best_dice"])); print(rows[-1], flush=True); del m
    out = pd.concat([done, pd.DataFrame(rows)]); out.to_csv(AB / "ablation_val_results.csv", index=False)
    pp = AB / "val_per_image.csv"; pd.concat([pd.read_csv(pp) if pp.exists() else pd.DataFrame(), pd.DataFrame(per)]).to_csv(pp, index=False)
else:
    v = pd.read_csv(AB / "ablation_val_results.csv").set_index("run_seed"); assert len(v), "validation results required before test"
    ids = sorted(p.stem for p in (C.IMAGE_ROOT / "b. Testing Set").glob("*.jpg")); assert len(ids) == 27
    tr = AB / "ablation_test_results.csv"; per_f = AB / "test_per_image.csv"; done = pd.read_csv(tr) if tr.exists() else pd.DataFrame(); rows = []; per = []
    for run in v.index:
        if len(done) and run in set(done.run_seed): continue
        m, _ = load(run); thr = float(v.loc[run, "threshold"]); t0 = time.strftime("%Y-%m-%dT%H:%M:%S"); ds = []
        for i in ids:
            rgb = C.load_rgb(C.image_path(i, "test")); gt = C.load_ground_truth(i, "EX", "test", rgb.shape[:2]); p = probs(m, rgb, run)
            r = C.pixel_metrics(gt, p, thr, compute_aupr=False); ds.append(r["Dice"]); per.append(dict(run_seed=run, run=v.loc[run, "run"], seed=int(v.loc[run, "seed"]), image=i, dice=r["Dice"], tp=r["tp"], fp=r["fp"], fn=r["fn"]))
        rows.append(dict(run_seed=run, run=v.loc[run, "run"], seed=int(v.loc[run, "seed"]), threshold=thr, test_dice_mean=float(np.mean(ds)), test_dice_sd=float(np.std(ds, ddof=1)), first_test_access=t0)); print(rows[-1], flush=True); del m
    pd.concat([done, pd.DataFrame(rows)]).to_csv(tr, index=False); pd.concat([pd.read_csv(per_f) if per_f.exists() else pd.DataFrame(), pd.DataFrame(per)]).to_csv(per_f, index=False)
