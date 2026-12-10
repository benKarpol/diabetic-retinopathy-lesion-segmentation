"""Official IDRiD test evaluation, v2 (run ONCE after thresholds are frozen).
Both inference modes (sliding 512/256 native, direct 512 resize) x all 5 specialists, strict fundus ROI mask,
ImageNet-normalised input, thresholds from results/thresholds_v2.json (calibrated on the 11 validation images with
the identical inference functions). Writes only to results/."""
import csv,json,sys,time,statistics,numpy as np
from pathlib import Path
import cv2,torch
import common as C
sys.path.insert(0,str(C.PROJECT_ROOT/"evaluation")); import infer as I
OUT=C.OUTPUT_ROOT/"results"; (OUT/"predictions").mkdir(parents=True,exist_ok=True); (OUT/"cache").mkdir(exist_ok=True)
MODES={"sliding":[("native",0)],"direct":[("direct",512)]}
NB=20000
def main():
    thr_file=OUT/"thresholds_v2.json"; thr=json.load(open(thr_file)); frozen_at=thr_file.stat().st_mtime
    dev=C.get_device(); test_ids=sorted(p.stem for p in (C.IMAGE_ROOT/"b. Testing Set").glob("*.jpg")); assert len(test_ids)==27
    rows=[]; runtimes={}
    for L in ("MA","HE","EX","SE","OD"):
        model=C.load_specialist(L,dev)
        for mode,modes in MODES.items():
            (OUT/"predictions"/mode).mkdir(exist_ok=True); t_tuned=thr[mode][L]["threshold"]
            hp=np.zeros(NB);hn=np.zeros(NB); per=[]
            for k,i in enumerate(test_ids):
                rgb=C.load_rgb(C.image_path(i,"test")); gt=C.load_ground_truth(i,L,"test",rgb.shape[:2]); present=gt is not None
                if gt is None: gt=np.zeros(rgb.shape[:2],np.uint8)
                if dev.type=="cuda": torch.cuda.synchronize()
                t0=time.perf_counter(); p=I.full_probs(model,rgb,dev,modes,True,True,True)
                if dev.type=="mps": torch.mps.synchronize()
                sec=time.perf_counter()-t0; runtimes.setdefault((L,mode),[]).append(sec)
                np.savez_compressed(OUT/"cache"/f"{mode}_{L}_{i}.npz",p=(p*255).round().astype(np.uint8))
                cv2.imwrite(str(OUT/"predictions"/mode/f"{i}_{L}.png"),((p>=t_tuned)*255).astype(np.uint8))
                for name,t in (("default_0.5",0.5),("val_tuned",t_tuned)):
                    m=C.pixel_metrics(gt,p,t,compute_aupr=(name=="default_0.5"))
                    rows.append(dict(lesion=L,mode=mode,threshold_name=name,threshold=t,image=i,gt_present=int(present),seconds=sec,
                        **{a:m[a] for a in ("Dice","IoU","Precision","Recall","tp","fp","fn")},AUPR=m["AUPR"] if name=="default_0.5" else rows[-1]["AUPR"]))
                if present:
                    g=gt.astype(bool); hp+=np.histogram(p[g],bins=NB,range=(0,1))[0]; hn+=np.histogram(p[~g],bins=NB,range=(0,1))[0]
                print(L,mode,k+1,"/27 %.1fs"%sec,flush=True)
            tp_=np.cumsum(hp[::-1])[::-1]; fp_=np.cumsum(hn[::-1])[::-1]; pr=tp_/np.maximum(tp_+fp_,1); rc=tp_/max(hp.sum(),1)
            pooled_aupr=float(np.sum((rc[:-1]-rc[1:])*pr[:-1])+rc[-1]*pr[-1])
            runtimes[(L,mode,"pooled_aupr")]=pooled_aupr
        del model
    # ---- tables
    fields=list(rows[0]); w=csv.DictWriter(open(OUT/"official_test_per_image.csv","w",newline=""),fieldnames=fields); w.writeheader(); w.writerows(rows)
    summ=[]
    for L in ("MA","HE","EX","SE","OD"):
        for mode in MODES:
            for tn in ("default_0.5","val_tuned"):
                for cohort in ("gt_available","all_27"):
                    sel=[r for r in rows if r["lesion"]==L and r["mode"]==mode and r["threshold_name"]==tn and (cohort=="all_27" or r["gt_present"])]
                    if cohort=="all_27" and L!="SE": continue
                    TP=sum(r["tp"] for r in sel);FP=sum(r["fp"] for r in sel);FN=sum(r["fn"] for r in sel)
                    row=dict(lesion=L,mode=mode,threshold_name=tn,threshold=sel[0]["threshold"],cohort=cohort,n=len(sel))
                    for a in ("Dice","IoU","Precision","Recall","AUPR"):
                        v=[r[a] for r in sel]; row[a+"_macro_mean"]=statistics.mean(v); row[a+"_macro_sd"]=statistics.stdev(v) if len(v)>1 else 0
                    row["Dice_micro"]=2*TP/max(2*TP+FP+FN,1);row["IoU_micro"]=TP/max(TP+FP+FN,1);row["Precision_micro"]=TP/max(TP+FP,1);row["Recall_micro"]=TP/max(TP+FN,1)
                    row["AUPR_micro_pooled_binned20000"]=runtimes[(L,mode,"pooled_aupr")] if cohort=="gt_available" else ""
                    summ.append(row)
    w=csv.DictWriter(open(OUT/"official_test_metrics.csv","w",newline=""),fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    rt={f"{L}|{m}":dict(median_s=statistics.median(v[1:]),sd_s=statistics.stdev(v[1:]),n=len(v)-1) for (L,m),v in runtimes.items() if isinstance(v,list) and len(v)>2}
    json.dump(dict(device=str(dev),hardware=C.hardware_info(dev),thresholds_frozen_at_mtime=frozen_at,test_started_after_freeze=True,runtime_excluding_first_call=rt,
        note="Session not strictly test-blind: aborted earlier run touched 19 MA test images; Part A diagnostics read IDRiD_66 (EX) and IDRiD_65 (HE) test images; no tuning used them."),open(OUT/"official_test_summary.json","w"),indent=1)
if __name__=="__main__": main()
