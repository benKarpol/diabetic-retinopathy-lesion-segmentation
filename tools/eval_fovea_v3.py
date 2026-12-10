"""Fovea heuristic validation v3 (no fitted parameters except the clearly labelled exploratory vertical offset).
Inputs: outputs/tables/fovea_true_matched.csv (true fovea by content-matched Part C images).
OD centre from (a) annotated OD mask (b) predicted OD mask (direct 512 inference, thr 0.22, largest component).
Lesion thresholds are the frozen validation thresholds (services/inference_service/thresholds_direct.json)."""
import sys, math, json
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch
from scipy import ndimage
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "evaluation")); sys.path.insert(0, str(R / "evaluation")); sys.path.insert(0, str(R / "services/quantification_service"))
import common as C, infer as I
from engine import assign_zone_nearest_pixel
OUT = R / "outputs/tables"; S8 = np.ones((3, 3), int)
VAL = {"IDRiD_02","IDRiD_07","IDRiD_08","IDRiD_09","IDRiD_15","IDRiD_16","IDRiD_18","IDRiD_35","IDRiD_41","IDRiD_44","IDRiD_48"}
THR = json.load(open(R / "services/inference_service/thresholds_direct.json"))["threshold_by_channel"]
KEY = {"OD": "optic_disc", "EX": "hard_exudates", "SE": "soft_exudates", "HE": "haemorrhages", "MA": "microaneurysms"}
DIRECT = [("direct", 512)]
def split_of(i):
    n = int(i.split("_")[1]); return "test" if n >= 55 else ("val" if i in VAL else "train")
def sp_dir(i): return "test" if int(i.split("_")[1]) >= 55 else "train"
def largest(m):
    l, n = ndimage.label(m, structure=S8)
    if n == 0: return m
    s = np.bincount(l.ravel()); s[0] = 0; return l == s.argmax()
def od_geom(od):
    ys, xs = np.nonzero(od); return xs.mean(), ys.mean(), 2 * math.sqrt(od.sum() / math.pi)
def heur(cx, cy, dd, W, k=2.5, v=0.35):
    sgn = 1.0 if cx < W / 2 else -1.0; return (cx + sgn * k * dd, cy + v * dd), sgn
def filt(m, minpx):
    if minpx <= 1: return m.astype(bool)
    l, n = ndimage.label(m, structure=S8)
    if n == 0: return m.astype(bool)
    s = np.bincount(l.ravel()); keep = s >= minpx; keep[0] = False; return keep[l]
def icc(x, y):
    if len(x) < 3: return float("nan")
    v = np.column_stack((x, y)).astype(float); n, k = v.shape; g = v.mean(); sm = v.mean(1); rm = v.mean(0)
    msr = k * ((sm - g) ** 2).sum() / (n - 1); msc = n * ((rm - g) ** 2).sum() / (k - 1)
    mse = ((v - sm[:, None] - rm[None] + g) ** 2).sum() / ((n - 1) * (k - 1)); den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den else float("nan")

def main():
    ann = pd.read_csv(OUT / "fovea_true_matched.csv"); dev = C.get_device()
    models = {L: C.load_specialist(L, dev) for L in KEY}
    per = []; comp = []   # per-image rows ; component rows (zone analysis)
    stash = {}
    for _, r in ann.iterrows():
        i = r.image_id; sp = sp_dir(i); rgb = C.load_rgb(C.image_path(i, sp)); H, W = rgb.shape[:2]
        assert (H, W) == (2848, 4288)
        true = (float(r.x), float(r.y))
        probs = {L: I.full_probs(models[L], rgb, dev, DIRECT, True, True, True) for L in KEY}
        pred = {L: (probs[L] >= THR[KEY[L]]) for L in KEY}
        pred["OD"] = largest(pred["OD"])
        if sp == "test":   # consistency with the stored official predictions
            for L in ("OD", "EX"):
                ref = cv2.imread(str(R / f"outputs/results/predictions/direct/{i}_{L}.png"), 0) > 127
                p = pred[L] if L != "OD" else (cv2.imread(str(R / f"outputs/results/predictions/direct/{i}_OD.png"), 0) > 127)
                assert (p != ref).sum() <= 5, (i, L, (p != ref).sum())
        gt = {L: C.load_ground_truth(i, L, sp, (H, W)) for L in KEY}
        stash[i] = (pred, gt)
        for src in ("gt", "pred"):
            od = (gt["OD"] > 0) if src == "gt" else pred["OD"]
            cx, cy, dd = od_geom(od); h, sgn = heur(cx, cy, dd, W)
            true_sgn = 1.0 if true[0] > cx else -1.0
            e = math.hypot(h[0] - true[0], h[1] - true[1])
            per.append(dict(image=i, split=split_of(i), od_source=src, od_cx=cx, od_cy=cy, dd_px=dd, mm_per_px=1.8 / dd,
                true_x=true[0], true_y=true[1], heur_x=h[0], heur_y=h[1], err_px=e, err_DD=e / dd, err_mm=e / dd * 1.8,
                signed_dx_DD=(h[0] - true[0]) * (true_sgn) / dd, signed_dy_DD=(h[1] - true[1]) / dd,
                side_rule=int(sgn), side_true=int(true_sgn), side_correct=int(sgn == true_sgn),
                true_fovea_offset_dx_DD=abs(true[0] - cx) / dd, true_fovea_offset_dy_DD=(true[1] - cy) / dd))
    P = pd.DataFrame(per)
    # exploratory vertical offset re-estimated on TRAIN (not val/test) images with GT OD
    tr = P[(P.od_source == "gt") & (P.split == "train")]
    v_new = float(tr.true_fovea_offset_dy_DD.mean()); n_tr = len(tr)
    ex = []
    for src in ("gt", "pred"):
        for _, r in P[P.od_source == src].iterrows():
            W = 4288; (hx, hy), _ = heur(r.od_cx, r.od_cy, r.dd_px, W, v=v_new)
            e = math.hypot(hx - r.true_x, hy - r.true_y); ex.append(dict(image=r.image, split=r.split, od_source=src, err_DD_vexpl=e / r.dd_px, err_DD_v035=r.err_DD))
    EX = pd.DataFrame(ex)
    # ---- summaries
    rows = []
    def stats(d, label, od):
        for col, nm in (("err_px", "error_px"), ("err_DD", "error_DD"), ("err_mm", "error_mm")):
            x = d[col].values; rows.append(dict(cohort=label, od_source=od, metric=nm, n=len(x), mean=x.mean(), median=np.median(x), sd=x.std(ddof=1) if len(x) > 1 else np.nan, max=x.max(), p95=np.percentile(x, 95)))
        rows.append(dict(cohort=label, od_source=od, metric="n_fail_gt_1DD", n=len(d), mean=int((d.err_DD > 1).sum())))
        rows.append(dict(cohort=label, od_source=od, metric="n_fail_gt_0.5DD", n=len(d), mean=int((d.err_DD > 0.5).sum())))
        rows.append(dict(cohort=label, od_source=od, metric="laterality_rule_accuracy", n=len(d), mean=d.side_correct.mean()))
        rows.append(dict(cohort=label, od_source=od, metric="signed_vertical_error_DD (heur-true, +=below)", n=len(d), mean=d.signed_dy_DD.mean(), median=d.signed_dy_DD.median(), sd=d.signed_dy_DD.std(ddof=1) if len(d) > 1 else np.nan, max=d.signed_dy_DD.max(), p95=np.nan))
        rows.append(dict(cohort=label, od_source=od, metric="signed_horizontal_error_DD (+=heuristic too far from OD)", n=len(d), mean=d.signed_dx_DD.mean() if False else d.signed_dx_DD.mean(), median=d.signed_dx_DD.median(), sd=d.signed_dx_DD.std(ddof=1) if len(d) > 1 else np.nan, max=d.signed_dx_DD.max(), p95=np.nan))
    for od in ("gt", "pred"):
        for label in ("train", "val", "test", "all"):
            d = P[(P.od_source == od) & ((P.split == label) | (label == "all"))]
            if len(d): stats(d, label, od)
        e = EX[(EX.od_source == od) & (EX.split == "test")]
        rows.append(dict(cohort="test", od_source=od, metric="EXPLORATORY error_DD with vertical offset %.3f DD (fit on %d TRAIN imgs, GT OD)" % (v_new, n_tr), n=len(e), mean=e.err_DD_vexpl.mean(), median=e.err_DD_vexpl.median(), sd=e.err_DD_vexpl.std(ddof=1), max=e.err_DD_vexpl.max(), p95=np.percentile(e.err_DD_vexpl, 95)))
        e0 = EX[(EX.od_source == od) & (EX.split == "test")]
        rows.append(dict(cohort="test", od_source=od, metric="reference error_DD with vertical offset 0.35", n=len(e0), mean=e0.err_DD_v035.mean(), median=e0.err_DD_v035.median(), sd=e0.err_DD_v035.std(ddof=1), max=e0.err_DD_v035.max(), p95=np.percentile(e0.err_DD_v035, 95)))
    S = pd.DataFrame(rows); P.to_csv(OUT / "fovea_validation_v3.csv", index=False); S.to_csv(OUT / "fovea_validation_v3_summary.csv", index=False)
    # ---- zone impact: component level, heuristic OD = predicted OD (deployment), plus GT-OD variant
    zrows = []; agg = []
    for src in ("pred", "gt"):
        for _, r in P[P.od_source == src].iterrows():
            i = r.image; pred, gt = stash[i]; mm = r.mm_per_px; minpx = int(math.ceil(0.001 / mm ** 2))
            tf = (r.true_y, r.true_x); hf = (r.heur_y, r.heur_x)
            for L in ("MA", "HE", "EX", "SE"):
                for kind, m in (("pred", pred[L]), ("gt", gt[L] if gt[L] is not None else None)):
                    if m is None: continue
                    m = filt(m > 0, minpx); lab, n = ndimage.label(m, structure=S8)
                    yy, xx = np.nonzero(lab); ll = lab[yy, xx]; order = np.argsort(ll, kind="stable"); yy, xx, ll = yy[order], xx[order], ll[order]
                    bounds = np.searchsorted(ll, np.arange(1, n + 2))
                    for j in range(1, n + 1):
                        pix = np.column_stack((yy[bounds[j - 1]:bounds[j]], xx[bounds[j - 1]:bounds[j]]))
                        for scheme in ("dd", "etdrs"):
                            zt, _ = assign_zone_nearest_pixel(pix, tf, mm, r.dd_px, scheme); zh, _ = assign_zone_nearest_pixel(pix, hf, mm, r.dd_px, scheme)
                            zrows.append(dict(image=i, split=r.split, od_source=src, lesion=L, mask=kind, scheme=scheme, comp=j, area_px=len(pix), area_mm2=len(pix) * mm ** 2, zone_true=zt, zone_heur=zh, changed=int(zt != zh)))
    Z = pd.DataFrame(zrows); Z.to_csv(OUT / "fovea_zone_changes_v3.csv", index=False)
    # change fractions (summary table appended to summary csv) and zone-wise agreement with TRUE fovea
    ch = []; ag = []
    for src in ("pred", "gt"):
        for cohort in ("test_matched", "all_matched"):
            zc = Z[(Z.od_source == src) & ((Z.split == "test") | (cohort == "all_matched"))]
            for (kind, scheme, L), g in zc.groupby(["mask", "scheme", "lesion"]):
                ch.append(dict(od_source=src, cohort=cohort, mask=kind, scheme=scheme, lesion=L, n_images=g.image.nunique(), n_components=len(g), frac_components_changed=g.changed.mean(), frac_area_changed=(g.area_mm2 * g.changed).sum() / g.area_mm2.sum()))
            for (scheme, L), g in zc.groupby(["scheme", "lesion"]):
                imgs = sorted(zc[(zc.scheme == scheme)].image.unique())
                for z in sorted(set(g.zone_true)):
                    xs, ys, kept = [], [], 0
                    for i in imgs:
                        gi = g[(g.image == i) & (g.zone_true == z)]
                        if L == "SE" and gt_missing(stash, i, "SE"): continue
                        xs.append(gi[gi["mask"] == "gt"].area_mm2.sum()); ys.append(gi[gi["mask"] == "pred"].area_mm2.sum())
                    xs, ys = np.array(xs), np.array(ys); d = ys - xs
                    ag.append(dict(od_source=src, cohort=cohort, scheme=scheme, lesion=L, zone_true_fovea=z, n_images=len(xs), n_images_nonzero_gt=int((xs > 0).sum()), icc_a1_area=icc(xs, ys), mae_mm2=np.abs(d).mean(), bias_mm2=d.mean(), gt_total_mm2=xs.sum(), pred_total_mm2=ys.sum()))
    pd.DataFrame(ag).to_csv(OUT / "fovea_zone_agreement_v3.csv", index=False)
    CH = pd.DataFrame(ch); CH.to_csv(OUT / "fovea_zone_change_fractions_v3.csv", index=False)
    # ---- histogram
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, src, t in zip(axs, ("gt", "pred"), ("Annotated OD", "Predicted OD")):
        d = P[P.od_source == src]; bins = np.linspace(0, 0.7, 15)
        ax.hist([d[d.split == s].err_DD for s in ("train", "val", "test")], bins=bins, stacked=True, label=["train", "val", "test"], color=["#4c78a8", "#f58518", "#54a24b"])
        ax.axvline(0.5, color="r", ls="--", lw=1); ax.axvline(d.err_DD.mean(), color="k", lw=1); ax.set_title(f"{t} (n={len(d)})"); ax.set_xlabel("Fovea error of 2.5 DD heuristic (disc diameters)")
    axs[0].set_ylabel("Images"); axs[0].legend(); fig.tight_layout(); fig.savefig(OUT / "fovea_error_hist.png", dpi=200)
    print(S.to_string()); print("v_new", v_new, n_tr); print(CH[CH.cohort == "test_matched"].to_string())
def gt_missing(stash, i, L): return stash[i][1][L] is None
if __name__ == "__main__": main()
