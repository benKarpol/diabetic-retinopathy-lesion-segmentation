"""G1 best/worst 5 + Spearman, G2 merged-component analysis, G3 class-imbalance table. Uses frozen predictions; descriptive only."""
import sys, numpy as np, pandas as pd, cv2
from pathlib import Path
from scipy import ndimage
from scipy.stats import spearmanr
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/"evaluation")); sys.path.insert(0,str(R/"evaluation"))
import common as C, infer as I
OUT=R/"outputs/tables"; V2=R/"outputs/results"; S8=np.ones((3,3),int)
tr,va=C.get_train_validation_ids(); te=sorted(p.stem for p in (C.IMAGE_ROOT/"b. Testing Set").glob("*.jpg"))
split_of=[("train",tr,"train"),("val",va,"train"),("test",te,"test")]
LES=("MA","HE","EX","SE")
# G3 + gt stats
imb=[];gt_area={};gt_comp={}
for name,idl,sp in split_of:
    acc={L:dict(px=0,comp=0,n=0,retina=0) for L in LES}
    for i in idl:
        rgb=C.load_rgb(C.image_path(i,sp)); fm=(I.fundus_mask(rgb)>0); ret=int(fm.sum())
        for L in LES:
            g=C.load_ground_truth(i,L,sp,rgb.shape[:2])
            if g is None: continue
            g=g>0; l,n=ndimage.label(g,structure=S8)
            a=acc[L]; a["px"]+=int(g.sum()); a["comp"]+=n; a["n"]+=1; a["retina"]+=ret
            if name=="test": gt_area[(L,i)]=int(g.sum()); gt_comp[(L,i)]=(n,l)
    for L in LES:
        a=acc[L]; imb.append(dict(split=name,lesion=L,images_with_gt=a["n"],lesion_pixels=a["px"],components=a["comp"],
          mean_component_px=a["px"]/max(a["comp"],1),lesion_fraction_of_retina_pct=100*a["px"]/max(a["retina"],1)))
pd.DataFrame(imb).to_csv(OUT/"class_imbalance.csv",index=False)
# G1
pi=pd.read_csv(V2/"official_test_per_image.csv"); pi=pi[(pi["mode"]=="direct")&(pi.threshold_name=="val_tuned")&(pi.gt_present==1)&pi.lesion.isin(LES)].copy()
pi["gt_area_px"]=[gt_area[(l,i)] for l,i in zip(pi.lesion,pi.image)]
bw=[];sp=[]
for L in LES:
    d=pi[pi.lesion==L].sort_values("Dice",ascending=False)
    for tag,s in (("best",d.head(5)),("worst",d.tail(5))):
        for _,r in s.iterrows(): bw.append(dict(lesion=L,rank_group=tag,image=r.image,Dice=r.Dice,gt_area_px=r.gt_area_px,precision=r.Precision,recall=r.Recall))
    rho,p=spearmanr(d.Dice,d.gt_area_px); sp.append(dict(lesion=L,n=len(d),spearman_rho_dice_vs_gt_area=rho,p_value=p))
pd.DataFrame(bw).to_csv(OUT/"best_worst5_per_lesion.csv",index=False); pd.DataFrame(sp).to_csv(OUT/"spearman_dice_vs_gt_area.csv",index=False)
# G2 raw (unfiltered) components, direct val_tuned preds
rows=[]
for L in LES:
    for i in te:
        if (L,i) not in gt_comp: continue
        n_g,_=gt_comp[(L,i)]; ga=gt_area[(L,i)]
        p=cv2.imread(str(V2/"predictions/direct"/f"{i}_{L}.png"),0)>127; l,n_p=ndimage.label(p,structure=S8)
        rows.append(dict(lesion=L,image=i,gt_components=n_g,pred_components=n_p,gt_px=ga,pred_px=int(p.sum()),
            gt_mean_comp_px=ga/max(n_g,1),pred_mean_comp_px=p.sum()/max(n_p,1)))
g2=pd.DataFrame(rows); g2.to_csv(OUT/"component_analysis_per_image.csv",index=False)
s=g2.groupby("lesion").agg(n=("image","count"),gt_comp_per_img=("gt_components","mean"),pred_comp_per_img=("pred_components","mean"),
   gt_mean_comp_px=("gt_mean_comp_px","mean"),pred_mean_comp_px=("pred_mean_comp_px","mean"),
   gt_total_px=("gt_px","sum"),pred_total_px=("pred_px","sum")).reset_index()
s["pooled_gt_mean_comp_px"]=s.gt_total_px/(s.gt_comp_per_img*s.n); s["pooled_pred_mean_comp_px"]=s.pred_total_px/(s.pred_comp_per_img*s.n)
s.to_csv(OUT/"component_analysis_summary.csv",index=False)
print(pd.DataFrame(imb).to_string()); print(pd.DataFrame(sp)); print(pd.DataFrame(bw).to_string()); print(s.to_string())
