import sys, time, statistics, json, torch, numpy as np, pandas as pd
from pathlib import Path
R=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(R/"evaluation")); sys.path.insert(0,str(R/"evaluation"))
import common as C, infer as I
ids=sorted(p.stem for p in (C.IMAGE_ROOT/"b. Testing Set").glob("*.jpg"))[:10]
imgs=[C.load_rgb(C.image_path(i,"test")) for i in ids]; rows=[]
for devname in ("mps","cpu"):
    dev=torch.device(devname); tot=[]
    models={L:C.load_specialist(L,dev) for L in ("MA","HE","EX","SE","OD")}
    I.full_probs(models["MA"],imgs[0],dev,[("direct",512)],True,True,True)  # warm-up
    for rgb in imgs:
        t0=time.perf_counter()
        for L,m in models.items(): I.full_probs(m,rgb,dev,[("direct",512)],True,True,True)
        if devname=="mps": torch.mps.synchronize()
        tot.append(time.perf_counter()-t0)
    rows.append(dict(device=devname,torch=torch.__version__,n_images=10,mean_total_s_5_specialists=np.mean(tot),median=statistics.median(tot),sd=statistics.stdev(tot),min=min(tot),max=max(tot)))
    print(rows[-1],flush=True)
pd.DataFrame(rows).to_csv(R/"outputs/tables/timing_recheck.csv",index=False)
