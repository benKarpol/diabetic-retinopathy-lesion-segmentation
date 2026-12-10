"""D6 exact (un-binned) pooled AUPR inside the fundus mask, direct mode. Re-runs inference only; no thresholds/ckpts touched."""
import sys, numpy as np, pandas as pd, torch
from pathlib import Path
from sklearn.metrics import average_precision_score
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/"evaluation")); sys.path.insert(0,str(R/"evaluation"))
import common as C, infer as I
dev=C.get_device(); ids=sorted(p.stem for p in (C.IMAGE_ROOT/"b. Testing Set").glob("*.jpg"))
rows=[]
for L in ("MA","HE","EX","SE"):
    m=C.load_specialist(L,dev); ys=[];ps=[]; per=[]
    for i in ids:
        rgb=C.load_rgb(C.image_path(i,"test")); gt=C.load_ground_truth(i,L,"test",rgb.shape[:2])
        if gt is None: continue
        p=I.full_probs(m,rgb,dev,[("direct",512)],True,True,True); fm=I.fundus_mask(rgb)>0
        y=(gt>0)[fm]; q=p[fm].astype(np.float32); ys.append(y); ps.append(q)
        per.append(average_precision_score(y,q) if y.any() else np.nan)
    y=np.concatenate(ys); q=np.concatenate(ps)
    rows.append(dict(lesion=L,n_images=len(ys),AUPR_exact_pooled_in_fundus=average_precision_score(y,q),AUPR_exact_per_image_macro=np.nanmean(per)))
    print(rows[-1],flush=True); del m
ex=pd.DataFrame(rows)
mt=pd.read_csv(R/"outputs/results/official_test_metrics.csv"); mt=mt[(mt["mode"]=="direct")&(mt.threshold_name=="val_tuned")&(mt.cohort=="gt_available")]
mt=mt.set_index("lesion")
ex["AUPR_binned20000_pooled"]=ex.lesion.map(mt.AUPR_micro_pooled_binned20000); ex["AUPR_macro_reported"]=ex.lesion.map(mt.AUPR_macro_mean)
ex["abs_diff_pooled"]=(ex.AUPR_exact_pooled_in_fundus-ex.AUPR_binned20000_pooled).abs()
ex.to_csv(R/"outputs/tables/aupr_exact_vs_binned.csv",index=False); print(ex.to_string())
