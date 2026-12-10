"""Area-agreement figures (x4, from clinical_validation_summary_direct_min0.001mm2.json) and training-curve figures (x5, from logs/*.csv) -> results_clean/figures/. Pure re-plot of saved data."""
import json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
CP = Path(__file__).resolve().parent; FIG = CP / "results_clean/figures"; FIG.mkdir(parents=True, exist_ok=True)
S = json.load(open(CP / "results_clean/results/clinical_validation_summary_direct_min0.001mm2.json")); T = {"MA": "Microaneurysms", "HE": "Haemorrhages", "EX": "Hard exudates", "SE": "Soft exudates"}
for L, ttl in T.items():
    g = [(e[L]["gt_area_mm2"], e[L]["pred_area_mm2"]) for e in S["per_image"] if e[L]["gt_available"]]; x = np.array([a for a, _ in g]); y = np.array([b for _, b in g]); st = S["agreement"][L]["area_mm2"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.4)); ax[0].scatter(x, y, s=22); m = max(x.max(), y.max()) * 1.05; ax[0].plot([0, m], [0, m], "k--", lw=1); ax[0].set_xlabel("GT area (mm$^2$, GT-OD scale)"); ax[0].set_ylabel("Predicted area (mm$^2$)")
    ax[0].set_title(f"{ttl}: n={len(x)}, ICC(A,1)={st['icc_a1']:.3f}, MAE={st['mae']:.3f}"); mean = (x + y) / 2; d = y - x
    ax[1].scatter(mean, d, s=22); ax[1].axhline(d.mean(), color="r"); ax[1].axhline(d.mean() + 1.96 * d.std(ddof=1), color="gray", ls="--"); ax[1].axhline(d.mean() - 1.96 * d.std(ddof=1), color="gray", ls="--")
    ax[1].set_xlabel("Mean of GT and predicted area (mm$^2$)"); ax[1].set_ylabel("Predicted - GT (mm$^2$)"); ax[1].set_title(f"Bland-Altman: bias {d.mean():.3f}"); fig.tight_layout(); fig.savefig(FIG / f"area_agreement_{L}.png", dpi=200); plt.close(fig)
for L in ("OD", "EX", "SE", "HE", "MA"):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for seed, ls in ((42, "-"), (7, "--")):
        f = CP / f"logs/{L}_clean_s{seed}.csv"
        if not f.exists(): continue
        d = pd.read_csv(f); ax[0].plot(d.epoch, d.train_loss, ls, color="#4c78a8", label=f"train s{seed}"); ax[0].plot(d.epoch, d.val_loss, ls, color="#f58518", label=f"val s{seed}")
        ax[1].plot(d.epoch, d.val_dice, ls, color="#54a24b", label=f"val Dice@0.5 s{seed}"); ax[1].plot(d.epoch, d.train_dice, ls, color="#9ecae1", label=f"train Dice@0.5 s{seed}")
        b = d.loc[d.val_dice.idxmax()]; ax[1].scatter([b.epoch], [b.val_dice], color="k", zorder=3, s=18)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(fontsize=7); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("Dice @0.5 (training resolution)"); ax[1].legend(fontsize=7); fig.suptitle(f"{L} clean retraining (dot = best epoch)"); fig.tight_layout(); fig.savefig(FIG / f"training_curves_{L}.png", dpi=200); plt.close(fig)
