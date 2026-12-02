import numpy as np
import cv2

LEVELS={'blur':[1,2,3,5],'resolution':[.5,.25,.125], 'jpeg':[90,70,50,30,10],
        'shadow':[.3,.5,.7,.9], 'darkening':[1.5,2,2.5,3,4], 'occlusion':[.1,.2,.3,.4]}
CONDITIONS=[('clean',0)]+[(k,v) for k,vs in LEVELS.items() for v in vs]
POSE=[('rotation',v) for v in [15,30,45]]

def label(kind,v): return 'clean' if kind=='clean' else f'{kind}_{v:g}'

def apply(img,kind,v,box=None,seed=0):
    h,w=img.shape[:2]; a=img.copy(); rng=np.random.default_rng(seed)
    if kind=='clean': return a
    if kind=='blur': return cv2.GaussianBlur(a,(0,0),v)
    if kind=='resolution': return cv2.resize(cv2.resize(a,(max(1,round(w*v)),max(1,round(h*v))),interpolation=cv2.INTER_AREA),(w,h),interpolation=cv2.INTER_LINEAR)
    if kind=='jpeg':
        ok,b=cv2.imencode('.jpg',cv2.cvtColor(a,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,int(v)])
        if not ok: raise ValueError('JPEG encode failed')
        return cv2.cvtColor(cv2.imdecode(b,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    if kind=='shadow':
        # Same side for a given image at every severity.
        ramp=np.linspace(1-v,1,w); ramp=ramp if rng.integers(2)==0 else ramp[::-1]
        return np.uint8(np.clip(a*ramp[None,:,None],0,255))
    if kind=='darkening': return np.uint8(255*(a.astype(float)/255)**v)
    if kind=='occlusion':
        if box is None or not np.all(np.isfinite(box)): box=[w*.2,h*.2,w*.8,h*.8]
        x1,y1,x2,y2=np.round(box).astype(int);x1,x2=np.clip([x1,x2],0,w);y1,y2=np.clip([y1,y2],0,h)
        if x2<=x1 or y2<=y1: return a
        # Full face-width band, centered at a fixed random vertical quantile.
        height=max(1,round((y2-y1)*v)); y=y1+round((y2-y1-height)*rng.uniform(.2,.8))
        a[y:y+height,x1:x2]=0; return a
    if kind=='rotation':
        center=(w/2,h/2); angle=v if rng.integers(2)==0 else -v
        return cv2.warpAffine(a,cv2.getRotationMatrix2D(center,angle,1),(w,h),borderMode=cv2.BORDER_REFLECT_101)
    raise ValueError(kind)
