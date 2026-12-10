"""Generates the explanatory figures in docs/images (schematics and a chart from results/tables; no fundus photographs).
usage: python docs/images/make_figures.py"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Ellipse, FancyArrowPatch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]


def box(ax, x, y, w, h, text, fc="#e8f1f8", ec="#2b5f8a", fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14, lw=1.5, color="#444"))


# 1. pipeline
fig, ax = plt.subplots(figsize=(12, 4.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.2); ax.axis("off")
box(ax, 0.1, 1.6, 1.6, 1.0, "Colour fundus\nphotograph", "#f3f3f3", "#666")
box(ax, 2.2, 1.6, 2.0, 1.0, "Preprocessing\ncrop to retina, green\nchannel + CLAHE, resize", fs=9)
box(ax, 4.7, 1.6, 2.0, 1.0, "5 specialist\nsegmentation models\n(UNet++ / EffNet-B4)", fs=9)
box(ax, 7.2, 1.6, 1.9, 1.0, "Per-lesion\nthreshold\n(tuned on validation)", fs=9)
box(ax, 9.6, 2.5, 2.2, 0.9, "Segmentation masks\nOD, EX, SE, HE, MA", "#e9f6ec", "#2f7d44", 9)
box(ax, 9.6, 0.4, 2.2, 1.7, "Quantification\nmm² area, counts,\ndistances, fovea zones,\ncoverage level", "#fff3e0", "#b36b00", 9)
for a, b in [(1.7, 2.2), (4.2, 4.7), (6.7, 7.2)]: arrow(ax, a, 2.1, b, 2.1)
arrow(ax, 9.1, 2.1, 9.6, 2.9); arrow(ax, 9.1, 2.1, 9.6, 1.4)
ax.text(6, 3.9, "From image to measurements", ha="center", fontsize=13, weight="bold")
ax.text(6, 0.3, "Optic-disc mask gives the pixel-to-mm scale; the UI shows overlays and a report", ha="center", fontsize=9, color="#444")
fig.savefig(OUT / "pipeline.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 2. model + training schematic
fig, ax = plt.subplots(figsize=(12, 4.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 4.6); ax.axis("off")
box(ax, 0.1, 1.8, 1.7, 1.0, "Image patch /\nfull image\n(S x S x 3)", "#f3f3f3", "#666", 9)
box(ax, 2.3, 1.8, 2.2, 1.0, "EfficientNet-B4 encoder\n(ImageNet initialisation)", fs=9)
box(ax, 5.0, 1.8, 2.2, 1.0, "UNet++ decoder\nwith scSE attention", fs=9)
box(ax, 7.7, 2.7, 1.8, 0.9, "Lesion-aware\nrefiner (MA, EX, OD)", "#e9f6ec", "#2f7d44", 8.5)
box(ax, 7.7, 1.4, 1.8, 1.0, "Attention head +\nimage-level presence\nhead (HE, SE)", "#e9f6ec", "#2f7d44", 8.5)
box(ax, 10.0, 1.8, 1.8, 1.0, "Probability map\nthreshold -> mask", "#e9f6ec", "#2f7d44", 9)
for a, b in [(1.8, 2.3), (4.5, 5.0)]: arrow(ax, a, 2.3, b, 2.3)
arrow(ax, 7.2, 2.4, 7.7, 3.1); arrow(ax, 7.2, 2.2, 7.7, 1.9); arrow(ax, 9.5, 3.1, 10.0, 2.5); arrow(ax, 9.5, 1.9, 10.0, 2.1)
box(ax, 2.3, 0.2, 7.2, 0.8, "Training: focal + Dice loss, positive-lesion-aware patch sampling, AdamW, cosine schedule,\nearly stopping on validation Dice; one model per target", "#fff8e1", "#a68a00", 9)
ax.text(6, 4.2, "Segmentation model (one specialist per target)", ha="center", fontsize=13, weight="bold")
fig.savefig(OUT / "model.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 3. quantification schematic (synthetic shapes, not an image of a retina)
fig, axs = plt.subplots(1, 2, figsize=(12, 5.2))
ax = axs[0]; ax.set_xlim(0, 10); ax.set_ylim(11, 0); ax.set_aspect("equal")
retina = Circle((5, 5), 4.8, fc="#3a2a22", ec="none"); ax.add_patch(retina)
ax.add_patch(Ellipse((8.1, 4.6), 1.5, 1.7, fc="#f2d060", ec="white", lw=1.5)); ax.text(8.1, 3.3, "optic disc\n(1.8 mm = scale)", color="white", ha="center", fontsize=8)
fov = (3.0, 5.3); ax.plot(*fov, "x", color="cyan", ms=9); ax.text(3.0, 5.0, "fovea (estimated)", color="cyan", ha="center", fontsize=8, va="bottom")
dd = 1.5 * 2 * 0.75 / 1.0
for k, c in zip((1, 2, 3), ("#ef4444", "#f97316", "#eab308")):
    ring = Circle(fov, k * 1.5, fc="none", ec=c, lw=1.5, ls="--"); ax.add_patch(ring); ring.set_clip_path(retina); ax.text(fov[0] + k * 1.5 * 0.7, fov[1] - k * 1.5 * 0.72, f"{k} DD", color=c, fontsize=8)
rng = np.random.default_rng(3)
for (x, y, s, col) in [(2.6, 5.9, .25, "#ffd24d"), (3.4, 4.6, .2, "#ffd24d"), (4.6, 6.8, .3, "#ffd24d"), (2.0, 3.3, .18, "#ff5555"), (4.8, 3.5, .22, "#ff5555"), (1.4, 7.0, .15, "#ff5555"), (3.3, 6.3, .08, "#55aaff"), (5.2, 5.4, .08, "#55aaff")]:
    ax.add_patch(Circle((x, y), s, fc=col, ec="none"))
ax.text(5, 10.6, "yellow: exudates   red: haemorrhages   blue: microaneurysms", color="black", ha="center", fontsize=8)
ax.set_title("Zones around the estimated fovea (schematic, synthetic shapes)", fontsize=10); ax.axis("off")
ax = axs[1]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
txt = ("1. Scale from the optic disc\n   disc area -> equal-area circle diameter D (px)\n   s = 1.8 mm / D   (mm per pixel)\n\n"
       "2. Area\n   A (mm²) = pixels x s²\n\n"
       "3. Components\n   connected regions -> count, largest region,\n   centroids (small regions filtered)\n\n"
       "4. Distance\n   to the optic disc and to the estimated fovea\n   in mm and in disc diameters (DD)\n\n"
       "5. Zones and coverage level\n   Zone 1: <= 1 DD, Zone 2: <= 2 DD, Zone 3: <= 3 DD, beyond\n   coverage level from total lesion area (mm²):\n   < 2 mild, < 5 moderate, < 10 severe, else critical")
ax.text(0, 9.8, txt, va="top", fontsize=10, family="monospace")
ax.set_title("Quantification steps", fontsize=10)
fig.savefig(OUT / "quantification.png", dpi=150, bbox_inches="tight"); plt.close(fig)

# 4. results chart from the CSV
df = pd.read_csv(ROOT / "results/tables/test_metrics_clean_direct.csv")
df = df[(df.threshold_name == "val_tuned") & (df.cohort == "gt_available")]
order = ["OD", "EX", "SE", "HE", "MA"]; names = {"OD": "Optic disc", "EX": "Hard exudates", "SE": "Soft exudates", "HE": "Haemorrhages", "MA": "Microaneurysms"}
df = df.set_index("lesion").loc[order]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.bar([names[l] for l in order], df.Dice_macro_mean, yerr=df.Dice_macro_sd, capsize=4, color="#2b7a9b")
for i, v in enumerate(df.Dice_macro_mean): ax.text(i, 0.02, f"{v:.2f}", ha="center", color="white", weight="bold")
ax.set_ylabel("Test Dice (mean ± SD over images)"); ax.set_ylim(0, 1.15); ax.set_title("Held-out test Dice per target (IDRiD, 27 test images)", fontsize=11)
plt.xticks(rotation=15); fig.savefig(OUT / "test_dice.png", dpi=150, bbox_inches="tight"); plt.close(fig)
print("done")
