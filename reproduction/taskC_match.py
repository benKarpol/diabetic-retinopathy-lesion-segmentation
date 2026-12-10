"""Match segmentation images (81) to Part C localization images (516) by image content (downscaled-pixel correlation), not by ID."""
import cv2, numpy as np, pandas as pd, glob, os
from pathlib import Path
L=Path("/private/tmp/claude-501/s/213200742540/scratchpad/loc/C. Localization/1. Original Images")
S=Path("data/1. Original Images")
def feat(p):
    im=cv2.imread(str(p)); im=cv2.resize(im,(96,64),interpolation=cv2.INTER_AREA).astype(np.float32).ravel(); im-=im.mean(); return im/ (np.linalg.norm(im)+1e-9)
loc={Path(p).stem:feat(p) for p in glob.glob(str(L/"*/*.jpg"))}; ln=list(loc); LM=np.stack([loc[k] for k in ln])
rows=[]
for p in sorted(glob.glob(str(S/"*/*.jpg"))):
    f=feat(p); c=LM@f; o=np.argsort(-c); rows.append(dict(seg_image=Path(p).stem,split=Path(p).parent.name,best_loc=ln[o[0]],corr_best=c[o[0]],corr_second=c[o[1]]))
d=pd.DataFrame(rows); d.to_csv("outputs/tables/seg_to_localization_match.csv",index=False)
print(d.describe()); print(d.sort_values("corr_best").head(8)); print((d.corr_best>0.98).sum(),len(d))
