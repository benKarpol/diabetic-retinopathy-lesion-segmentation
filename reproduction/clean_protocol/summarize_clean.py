"""ablation_summary.csv + figures. Paired bootstrap (2000, seed 42) over images when a config has 1 seed; range over seeds when >=2."""
import csv, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
A = Path(__file__).parent / "ablation"
v = pd.read_csv(A / "ablation_val_results.csv"); vp = pd.read_csv(A / "val_per_image.csv")
tp = (A / "test_per_image.csv"); t = pd.read_csv(A / "ablation_test_results.csv") if (A / "ablation_test_results.csv").exists() else None
tpi = pd.read_csv(tp) if tp.exists() else None
rng = np.random.default_rng(42); rows = []
def per_cfg(df, run): return df[df.run_seed.str.startswith("EX_" + run + "_s")]
def seed_dice(pi, run):  # image-wise mean over seeds
    d = per_cfg(pi, run).pivot_table(index="image", values="dice", aggfunc="mean"); return d.dice
for run in v.run.unique():
    r = dict(config=run, n_seeds=int((v.run == run).sum()), seeds=" ".join(map(str, v[v.run == run].seed)))
    for tag, res, pi, col in (("val", v, vp, "val_dice_macro"), ("test", t, tpi, "test_dice_mean")):
        if res is None: continue
        x = res[res.run == run][col]; b = res[res.run == "baseline"][col]
        r[f"{tag}_dice_mean"] = x.mean(); r[f"{tag}_dice_min"] = x.min(); r[f"{tag}_dice_max"] = x.max(); r[f"{tag}_delta_vs_baseline"] = x.mean() - b.mean()
        if run != "baseline":
            d = (seed_dice(pi, run) - seed_dice(pi, "baseline")).values; n = len(d); bs = d[rng.integers(0, n, (2000, n))].mean(1)
            r[f"{tag}_delta_boot_lo"], r[f"{tag}_delta_boot_hi"] = np.percentile(bs, [2.5, 97.5])
            r[f"{tag}_delta_exceeds_noise"] = bool((np.percentile(bs, 2.5) > 0) or (np.percentile(bs, 97.5) < 0)) if r["n_seeds"] == 1 else bool(abs(r[f"{tag}_delta_vs_baseline"]) > max(x.max() - x.min(), b.max() - b.min()))
    rows.append(r)
pd.DataFrame(rows).to_csv(A / "ablation_summary.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4.5)); order = list(v.run.unique()); m = [v[v.run == r].val_dice_macro.mean() for r in order]
ax.bar(order, m, color="#9ecae1")
for k, r in enumerate(order): ax.scatter([k] * (v.run == r).sum(), v[v.run == r].val_dice_macro, color="k", zorder=3)
ax.set_ylabel("Validation Dice (macro, 11 images, tuned threshold)"); ax.set_title("EX ablation on the clean protocol: validation Dice (dots = seeds, tuned threshold)"); plt.xticks(rotation=25, ha="right"); plt.tight_layout(); plt.savefig(A / "ablation_val_dice_bar.png", dpi=200)
fig, ax = plt.subplots(figsize=(9, 5))
for f in sorted([f for f in glob.glob(str(A / "logs/EX_*_s*.csv")) if "sanity" not in f]):
    d = pd.read_csv(f); ax.plot(d.epoch, d["val_dice"], label=Path(f).stem, lw=1)
ax.set_xlabel("epoch"); ax.set_ylabel("validation Dice @0.5 (512-resized ROI)"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(A / "ablation_training_curves.png", dpi=200)
