"""D3 predicted-OD scale agreement, D4 bootstrap CIs, D5 OD Jaccard. Uses frozen v2 predictions (direct, val_tuned); no tuning."""
import sys, math, json, csv
from pathlib import Path
import numpy as np, pandas as pd, cv2
from scipy import ndimage
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/"evaluation"))
import eval_clinical_validation as E
import common as C
OUT=R/"outputs"/"tables"; V2=R/"outputs"/"results"
MIN_MM2=0.001; LES=E.EVALUATED_LESIONS
ids=sorted(p.stem for p in (C.IMAGE_ROOT/"b. Testing Set").glob("*.jpg"))
S8=np.ones((3,3),int)
def largest(m):
    l,n=ndimage.label(m,structure=S8)
    if n==0: return m
    s=np.bincount(l.ravel()); s[0]=0; return l==s.argmax()
def diam(m): return 2*math.sqrt(m.sum()/math.pi)
rows=[]; scale=[]; data={}  # data[lesion][scale_kind] lists
for k in LES: data[k]={"gt":{"area_gt":[],"area_pred":[],"cnt_gt":[],"cnt_pred":[]},"pred":{"area_gt":[],"area_pred":[],"cnt_gt":[],"cnt_pred":[]}}
for i in ids:
    rgb=C.load_rgb(C.image_path(i,"test")); sh=rgb.shape[:2]
    odg=C.load_ground_truth(i,"OD","test",sh)>0
    odp=largest(cv2.imread(str(V2/"predictions/direct"/f"{i}_OD.png"),0)>127)
    dg,dp=diam(odg),diam(odp)
    scale.append(dict(image=i,od_diam_gt_px=dg,od_diam_pred_px=dp,diam_err_pct=100*(dp-dg)/dg,
        scale_err_pct=100*((1.8/dp)-(1.8/dg))/(1.8/dg),area_factor_pct=100*((dg/dp)**2-1)))
    for L in LES:
        gt=C.load_ground_truth(i,L,"test",sh)
        if gt is None: continue
        pr=cv2.imread(str(V2/"predictions/direct"/f"{i}_{L}.png"),0)>127
        for kind,d in (("gt",dg),("pred",dp)):
            mm=1.8/d; mp=int(math.ceil(MIN_MM2/mm**2))
            g=E._filter_min_size(gt,mp); p=E._filter_min_size(pr,mp)
            D=data[L][kind]; D["area_gt"].append(g.sum()*mm**2); D["area_pred"].append(p.sum()*mm**2)
            D["cnt_gt"].append(E._component_count(g)); D["cnt_pred"].append(E._component_count(p))
sc=pd.DataFrame(scale); sc.to_csv(OUT/"od_scale_error_per_image.csv",index=False)
summ=sc.drop(columns="image").agg(["mean","std","median","min","max"]).T; summ.to_csv(OUT/"od_scale_error_summary.csv")
# D3 table
out=[]
for L in LES:
    for q,a,b in (("Area (mm^2)","area_gt","area_pred"),("Component count","cnt_gt","cnt_pred")):
        for kind,lab in (("gt","GT-OD scale"),("pred","predicted-OD scale")):
            m=E._agreement_metrics(data[L][kind][a],data[L][kind][b]); out.append(dict(lesion=L,quantity=q,scale_source=lab,**m))
pd.DataFrame(out).to_csv(OUT/"clinical_quantification_predscale.csv",index=False)
# also area relative error per lesion (median abs % error of predicted vs gt area) propagation of scale error
prop=[]
for L in LES:
    ag=np.array(data[L]["gt"]["area_pred"]); ap=np.array(data[L]["pred"]["area_pred"])
    prop.append(dict(lesion=L,mean_abs_pct_change_pred_area_gtscale_to_predscale=float(np.mean(np.abs(ap-ag)/np.maximum(ag,1e-12))*100),
        mean_signed_pct=float(np.mean((ap-ag)/np.maximum(ag,1e-12))*100)))
pd.DataFrame(prop).to_csv(OUT/"scale_error_propagation_to_area.csv",index=False)
# D4 bootstrap
rng=np.random.default_rng(42); B=2000
pi=pd.read_csv(V2/"official_test_per_image.csv"); pi=pi[(pi["mode"]=="direct")&(pi.threshold_name=="val_tuned")&(pi.gt_present==1)]
res=[]
def ci(x): return np.nanpercentile(x,[2.5,97.5])
for L in ("MA","HE","EX","SE","OD"):
    d=pi[pi.lesion==L].Dice.values; n=len(d); idx=rng.integers(0,n,(B,n)); bs=d[idx].mean(1); lo,hi=ci(bs)
    res.append(dict(metric=f"Dice macro {L}",n=n,estimate=d.mean(),ci_lo=lo,ci_hi=hi))
for kind,lab in (("gt","GT-OD scale"),("pred","pred-OD scale")):
  for L in LES:
    for q,a,b in (("area","area_gt","area_pred"),("count","cnt_gt","cnt_pred")):
        x=np.array(data[L][kind][a],float); y=np.array(data[L][kind][b],float); n=len(x); idx=rng.integers(0,n,(B,n))
        bs=np.array([E._icc_absolute_agreement(x[j],y[j]) for j in idx])
        res.append(dict(metric=f"ICC(A,1) {q} {L} [{lab}]",n=n,estimate=E._icc_absolute_agreement(x,y),ci_lo=np.nanpercentile(bs,2.5),ci_hi=np.nanpercentile(bs,97.5)))
pd.DataFrame(res).to_csv(OUT/"bootstrap_ci.csv",index=False)
# D5 OD Jaccard
od=pi[pi.lesion=="OD"]; tp,fp,fn=od.tp.sum(),od.fp.sum(),od.fn.sum()
pd.DataFrame([dict(jaccard_macro_mean=od.IoU.mean(),jaccard_macro_sd=od.IoU.std(),jaccard_pooled=tp/(tp+fp+fn),dice_macro=od.Dice.mean(),n=len(od))]).to_csv(OUT/"od_jaccard.csv",index=False)
print(pd.DataFrame(res).to_string()); print(summ); print(pd.DataFrame(prop)); print(pd.read_csv(OUT/"od_jaccard.csv").T)
print(pd.DataFrame(out).to_string())
