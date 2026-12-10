"""Unified inference for results. Probabilities returned in ORIGINAL image frame (H,W) float32."""
import sys, math, numpy as np, cv2, torch
sys.path.insert(0,"evaluation")
import common as C
IMN=np.array([0.485,0.456,0.406],np.float32); STD=np.array([0.229,0.224,0.225],np.float32)

def fundus_mask(rgb):
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY); b=(g>12).astype(np.uint8)
    b=cv2.morphologyEx(b,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(b)
    if n<2: return np.ones_like(b,bool)
    k=1+int(np.argmax(st[1:,cv2.CC_STAT_AREA])); m=(lab==k).astype(np.uint8)
    cnt,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=np.zeros_like(m); cv2.drawContours(out,cnt,-1,1,-1)
    return cv2.erode(out,np.ones((9,9),np.uint8)).astype(bool)

def _prep(img,norm):
    t=img.astype(np.float32)/255.
    if norm: t=(t-IMN)/STD
    return t.transpose(2,0,1)

def _run(model,tiles,dev,bs=4):
    outs=[]
    for i in range(0,len(tiles),bs):
        x=torch.from_numpy(np.stack(tiles[i:i+bs])).to(dev)
        with torch.inference_mode():
            o=model.model(x)
            if isinstance(o,tuple): o=o[0]
            outs.append(torch.sigmoid(o)[:,0].float().cpu().numpy())
    return np.concatenate(outs)

def roi_probs(model,roi,dev,mode,norm=True):
    """mode: ('direct',S) | ('tiled',S) resize long side to S then 512/256 windows | ('native',0)"""
    h,w=roi.shape[:2]
    kind,S=mode
    if kind=="direct":
        r=cv2.resize(roi,(S,S),interpolation=cv2.INTER_LINEAR)
        p=_run(model,[_prep(r,norm)],dev)[0]
        return cv2.resize(p,(w,h),interpolation=cv2.INTER_LINEAR)
    if kind=="tiled": sc=S/max(h,w); nw,nh=max(512,round(w*sc)),max(512,round(h*sc)); r=cv2.resize(roi,(nw,nh),interpolation=cv2.INTER_AREA if sc<1 else cv2.INTER_LINEAR)
    else: r=roi; nh,nw=h,w
    win,st=512,256
    ph=max(win,math.ceil(max(0,nh-win)/st)*st+win); pw=max(win,math.ceil(max(0,nw-win)/st)*st+win)
    pad=np.pad(r,((0,ph-nh),(0,pw-nw),(0,0)),mode="reflect")
    ys=list(range(0,ph-win+1,st)); xs=list(range(0,pw-win+1,st))
    co=[(y,x) for y in ys for x in xs]
    tiles=[_prep(pad[y:y+win,x:x+win],norm) for y,x in co]
    ps=_run(model,tiles,dev)
    acc=np.zeros((ph,pw),np.float32); cnt=np.zeros((ph,pw),np.float32)
    for (y,x),p in zip(co,ps): acc[y:y+win,x:x+win]+=p; cnt[y:y+win,x:x+win]+=1
    p=(acc/np.maximum(cnt,1))[:nh,:nw]
    return cv2.resize(p,(w,h),interpolation=cv2.INTER_LINEAR) if p.shape!=(h,w) else p

def restore_to_frame(roi_p,bbox,shape):
    x,y,w,h=bbox; out=np.zeros(shape,np.float32); out[y:y+h,x:x+w]=roi_p; return out

def full_probs(model,rgb,dev,modes,norm=True,clahe=True,mask=True):
    roi,(x,y,w,h)=C.preprocess_idrid_roi(rgb,apply_clahe=clahe)
    ps=[roi_probs(model,roi,dev,m,norm) for m in modes]
    p=np.mean(ps,axis=0).astype(np.float32)
    out=restore_to_frame(p,(x,y,w,h),rgb.shape[:2])
    if mask: out[~fundus_mask(rgb)]=0
    return np.clip(np.nan_to_num(out),0,1)
