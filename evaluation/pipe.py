import sys, numpy as np, cv2, torch
sys.path.insert(0,"evaluation")
import common as C
IMN=np.array([0.485,0.456,0.406],np.float32)[:,None,None]; STD=np.array([0.229,0.224,0.225],np.float32)[:,None,None]
def tensor(img,dev,norm,size=512):
    r=cv2.resize(img,(size,size),interpolation=cv2.INTER_LINEAR)
    t=r.transpose(2,0,1).astype(np.float32)/255.
    if norm: t=(t-IMN)/STD
    return torch.from_numpy(t).unsqueeze(0).to(dev)
def raw_output(m,t):
    with torch.inference_mode(): o=m.model(t)
    if isinstance(o,tuple): o=o[0]
    return o[0,0].float().cpu().numpy()
