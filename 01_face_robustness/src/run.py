"""Run a closed benchmark on the public LFW protocol. Outputs anonymous metric logs only."""
from pathlib import Path
import argparse, json, time, sys, hashlib, platform, importlib.metadata as md
import numpy as np, pandas as pd, cv2
from PIL import Image
from tqdm.auto import tqdm
from .data import prepare
from .models import Models,crop
from .degrade import CONDITIONS,POSE,apply,label
from .metrics import verify,identify,paired_bootstrap

MODELS=['FaceNet-style','ArcFace-style']
EXP=['exp01_baseline','exp02_perturbations','exp03_model_comparison','exp04_detector_ablation','exp05_pose']
SEVERE=[('blur',5),('resolution',.125),('occlusion',.4),('darkening',4),('jpeg',10),('shadow',.9)]

def atomic_npz(p,**kwargs):
    tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**kwargs);tmp.replace(p)

def load_image(p):
    with Image.open(p) as im: return np.array(im.convert('RGB').resize((250,250)))

class Runner:
    def __init__(self,root,batch):
        self.root=Path(root);self.batch=batch;self.paths,self.pairs,self.gallery,self.probes=prepare(root)
        p=self.pairs; self.anchor=p.anchor.to_numpy();self.probe=p.probe.to_numpy();self.y=p.same.to_numpy();self.fold=p.fold.to_numpy()
        self.allids=np.unique(np.r_[self.anchor,self.probe,self.gallery,self.probes]);self.qids=np.unique(np.r_[self.probe,self.probes]);self.models=None
        self.cache=self.root/'data/processed/cache';self.cache.mkdir(parents=True,exist_ok=True)
        # Cache provenance: code hash and benchmark version. Avoid stale caches on changes.
        self.version=hashlib.sha256(b''.join((self.root/'src'/n).read_bytes() for n in ['data.py','degrade.py','models.py','run.py'])).hexdigest()[:12]
        self.clean=self.encode('clean',0)
    def encode(self,kind,v,oracle=False):
        tag=label(kind,v);file=self.cache/f'{self.version}_{tag}_{"oracle" if oracle else "dynamic"}.npz'
        ids=self.allids if kind=='clean' else self.qids
        if file.exists():
            with np.load(file) as a: return {k:a[k] for k in a.files}
        if self.models is None:self.models=Models(self.root)
        n=len(self.paths);emb=np.zeros((2,n,512),np.float32);valid=np.zeros(n,bool);boxes=np.full((n,4),np.nan,np.float32);landmarks=np.full((n,5,2),np.nan,np.float32)
        t=time.perf_counter()
        for start in tqdm(range(0,len(ids),self.batch),desc=tag+(' oracle' if oracle else '')):
            ii=ids[start:start+self.batch];imgs=[]
            for i in ii:
                img=load_image(self.paths[i]); box=None if kind=='clean' else self.clean['boxes'][i]
                imgs.append(apply(img,kind,v,box,seed=int(i)))
            det=[(self.clean['boxes'][i],self.clean['landmarks'][i]) for i in ii] if oracle else self.models.detect(imgs)
            for i,(b,l) in zip(ii,det):boxes[i]=b;landmarks[i]=l;valid[i]=np.isfinite(b).all()
            f,a=self.models.encode([crop(im,b) for im,(b,l) in zip(imgs,det)])
            emb[:,ii]=np.stack([f,a]); assert np.isfinite(emb[:,ii]).all()
        result=dict(emb=emb,valid=valid,boxes=boxes,landmarks=landmarks,seconds=np.array(time.perf_counter()-t))
        atomic_npz(file,**result);return result
    def eval(self,exp,kind,v,mode='fallback',query=None):
        d=self.clean if kind=='clean' else self.encode(kind,v) if query is None else query
        out=self.root/'results'/exp;out.mkdir(exist_ok=True,parents=True);tag=label(kind,v)
        summary=[];folds=[];pairs=[];ids=[]
        for mi,model in enumerate(MODELS):
            base=self.clean['emb'][mi];q=d['emb'][mi];cv=self.clean['valid'];dv=d['valid']
            s=np.sum(base[self.anchor]*q[self.probe],axis=1);cs=np.sum(base[self.anchor]*base[self.probe],axis=1)
            detected=cv[self.anchor]&dv[self.probe]; clean_det=cv[self.anchor]&cv[self.probe]
            strict=mode!='fallback'; pv=detected if strict else np.ones(len(s),bool); pc=clean_det if strict else np.ones(len(s),bool)
            vr,fr=verify(self.y,s,self.fold,pv,cs,pc)
            gv=cv[self.gallery] if strict else np.ones(len(self.gallery),bool);qv=dv[self.probes] if strict else np.ones(len(self.probes),bool)
            ir,correct,top=identify(base[self.gallery],q[self.probes],np.arange(len(self.gallery)),gv,qv)
            # Fixed denominator and diagnostic coverage; fallback scores available even if detection failed.
            summary.append(dict(model=model,condition=tag,family=kind,level=v,mode=mode,n_pairs=len(s),n_gallery=len(self.gallery),
                probe_detection=float(dv[self.qids].mean()),pair_detection=float(detected.mean()),id_detection=float((cv[self.gallery]&dv[self.probes]).mean()),
                clean_detection=float(cv[self.allids].mean()),inference_seconds_both_models=float(d['seconds']),**vr,**ir))
            fr=fr.assign(model=model,condition=tag,mode=mode);folds.append(fr)
            pairs.append(pd.DataFrame(dict(model=model,condition=tag,mode=mode,pair_id=self.pairs.pair_id,fold=self.fold,same=self.y,score=s,detected=detected,valid=pv)))
            ids.append(pd.DataFrame(dict(model=model,condition=tag,mode=mode,probe_id=np.arange(len(correct)),correct=correct,top_score=np.where(np.isfinite(top),top,np.nan),detected=cv[self.gallery]&dv[self.probes],valid=qv&gv)))
        for name,rows in [('summary',pd.DataFrame(summary)),('folds',pd.concat(folds)),('pair_scores',pd.concat(pairs)),('identification',pd.concat(ids))]:
            rows.to_csv(out/f'{tag}__{mode}__{name}.csv',index=False)
        return pd.DataFrame(summary)
    def natural_pose(self):
        # Proxy, not a yaw angle: nose displacement from eye midpoint along eye axis.
        lm=self.clean['landmarks'];eyes=lm[:,1]-lm[:,0];dist=np.linalg.norm(eyes,axis=1)
        proxy=np.abs(np.sum((lm[:,2]-(lm[:,0]+lm[:,1])/2)*eyes,axis=1))/np.maximum(dist**2,1e-8)
        out=self.root/'results'/EXP[4];rows=[]
        for mi,model in enumerate(MODELS):
            base=self.clean['emb'][mi];v=self.clean['valid'];qproxy=proxy[self.probes];pproxy=proxy[self.probe]
            _,correct,_=identify(base[self.gallery],base[self.probes],np.arange(len(self.gallery)),v[self.gallery],v[self.probes])
            score=np.sum(base[self.anchor]*base[self.probe],axis=1)
            for name,lo,hi in [('low',0,.15),('medium',.15,.30),('high',.30,np.inf)]:
                q=(qproxy>=lo)&(qproxy<hi);p=(pproxy>=lo)&(pproxy<hi)&v[self.anchor]&v[self.probe]
                from sklearn.metrics import roc_auc_score
                auc=roc_auc_score(self.y[p],score[p]) if len(np.unique(self.y[p]))==2 else np.nan
                rows.append(dict(model=model,proxy_bin=name,n_probes=int(q.sum()),rank1=float(correct[q].mean()) if q.any() else np.nan,n_pairs=int(p.sum()),n_positive=int(self.y[p].sum()),auc=auc,missing_probe_landmarks=int((~np.isfinite(qproxy)).sum())))
        pd.DataFrame(rows).to_csv(out/'natural_pose_proxy.csv',index=False)

    def run(self,stage):
        if stage in ('all','1'):
            print(self.eval(EXP[0],'clean',0).to_string(index=False))
        if stage in ('all','2'):
            for k,v in CONDITIONS[1:]: self.eval(EXP[1],k,v)
        if stage in ('all','3'):
            compare(self.root)
        if stage in ('all','4'):
            for k,v in [('clean',0)]+SEVERE:
                self.eval(EXP[3],k,v,'strict')
                if k!='clean':self.eval(EXP[3],k,v,'oracle',self.encode(k,v,oracle=True))
            matched_ablation(self.root)
        if stage in ('all','5'):
            for k,v in POSE:self.eval(EXP[4],k,v)
            self.natural_pose()
        if self.models is not None:
            info={'python':sys.version,'platform':platform.platform(),'torch_device':self.models.device,'arc_providers':self.models.arc.get_providers(),'cache_version':self.version,'batch':self.batch,'seed':0}
            import torch
            info['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            info['packages']={k:md.version(k) for k in ['torch','torchvision','facenet-pytorch','onnxruntime-gpu','numpy','scikit-learn','pandas'] if installed(k)}
            (self.root/'results'/'environment.json').write_text(json.dumps(info,indent=2))

def matched_ablation(root):
    folder=Path(root)/'results'/EXP[3];rows=[]
    for k,v in SEVERE:
        tag=label(k,v)
        a=pd.read_csv(folder/f'{tag}__strict__identification.csv')
        b=pd.read_csv(folder/f'{tag}__oracle__identification.csv')
        for model in MODELS:
            x=a[a.model==model].merge(b[b.model==model],on='probe_id',suffixes=('_dynamic','_oracle'))
            z=x[x.valid_dynamic & x.valid_oracle]
            rows.append(dict(model=model,condition=tag,n_common=len(z),dynamic_rank1=z.correct_dynamic.mean(),oracle_rank1=z.correct_oracle.mean()))
    pd.DataFrame(rows).to_csv(folder/'matched_detected_rank1.csv',index=False)

def installed(k):
    try:md.version(k);return True
    except md.PackageNotFoundError:return False

def compare(root):
    root=Path(root);out=root/'results'/EXP[2];out.mkdir(exist_ok=True,parents=True)
    rows=[];summ=[]
    for k,v in CONDITIONS:
        tag=label(k,v);folder=root/'results'/EXP[0 if k=='clean' else 1]
        p=folder/f'{tag}__fallback__identification.csv';s=folder/f'{tag}__fallback__summary.csv'
        if not p.exists() or not s.exists(): raise FileNotFoundError(f'Run experiments 01 and 02 first: {p}')
        df=pd.read_csv(p);summ.append(pd.read_csv(s));a=df[df.model==MODELS[0]].sort_values('probe_id');b=df[df.model==MODELS[1]].sort_values('probe_id');assert np.array_equal(a.probe_id,b.probe_id)
        delta,lo,hi=paired_bootstrap(a.correct,b.correct);rows.append(dict(condition=tag,arc_minus_facenet=delta,ci95_low=lo,ci95_high=hi,n=len(a)))
    pd.concat(summ).to_csv(out/'all_conditions.csv',index=False);pd.DataFrame(rows).to_csv(out/'paired_rank1_differences.csv',index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='.');ap.add_argument('--stage',choices=['all','1','2','3','4','5'],default='all');ap.add_argument('--batch',type=int,default=32);args=ap.parse_args()
    if args.stage=='3':compare(args.root)
    else:Runner(args.root,args.batch).run(args.stage)
