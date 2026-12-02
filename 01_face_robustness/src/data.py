"""Download official benchmark via scikit-learn's documented Figshare mirror."""
from pathlib import Path
import hashlib, tarfile, urllib.request, time
import numpy as np
import pandas as pd

FILES={
 'lfw-funneled.tgz':('5976015','b47c8422c8cded889dc5a13418c4bc2abbda121092b3533a83306f90d900100a'),
 'pairs.txt':('5976006','ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592')}

def download(url,dest,sha=None):
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    def check(p):
        if not p.exists(): return False
        if sha is None: return p.stat().st_size>0
        h=hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
        return h.hexdigest()==sha
    if check(dest): return dest
    for attempt in range(3):
        tmp=dest.with_suffix(dest.suffix+'.part')
        try:
            with urllib.request.urlopen(url,timeout=90) as r,tmp.open('wb') as f:
                while chunk:=r.read(1024*1024): f.write(chunk)
            if not check(tmp): raise ValueError('Download checksum mismatch')
            tmp.replace(dest); return dest
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt==2: raise
            time.sleep(3)

def prepare(root):
    raw=Path(root)/'data/raw'; raw.mkdir(parents=True,exist_ok=True)
    for name,(fid,sha) in FILES.items(): download('https://ndownloader.figshare.com/files/'+fid,raw/name,sha)
    folder=raw/'lfw_funneled'
    if not folder.exists() or len(list(folder.glob('*/*.jpg')))!=13233:
        with tarfile.open(raw/'lfw-funneled.tgz') as t: t.extractall(raw,filter='data')
    paths=sorted(folder.glob('*/*.jpg')); assert len(paths)==13233
    index={str(p.relative_to(folder)):i for i,p in enumerate(paths)}
    def lookup(name,n): return index[f'{name}/{name}_{int(n):04d}.jpg']
    lines=(raw/'pairs.txt').read_text().splitlines(); assert list(map(int,lines[0].split()))==[10,300]
    pairs=[]
    for i,line in enumerate(lines[1:]):
        x=line.split(); same=len(x)==3
        a,b=(lookup(x[0],x[1]),lookup(x[0],x[2])) if same else (lookup(x[0],x[1]),lookup(x[2],x[3]))
        pairs.append((i,i//600,int(same),a,b))
    pairs=pd.DataFrame(pairs,columns=['pair_id','fold','same','anchor','probe']); assert len(pairs)==6000
    assert (pairs.groupby('fold').same.agg(['count','sum']).values==[600,300]).all()
    groups={}
    for i,p in enumerate(paths): groups.setdefault(p.parent.name,[]).append(i)
    # Random but fixed, without selecting favorable clean faces.
    rng=np.random.default_rng(0); gallery=[]; probes=[]
    for ids in groups.values():
        if len(ids)>=2:
            a,b=rng.choice(ids,2,replace=False); gallery.append(a);probes.append(b)
    assert len(gallery)==1680
    proc=Path(root)/'data/processed'; proc.mkdir(exist_ok=True,parents=True)
    pairs.to_csv(proc/'lfw_pairs_index.csv',index=False)
    pd.DataFrame({'gallery_index':range(len(gallery)),'anchor':gallery,'probe':probes}).to_csv(proc/'lfw_identification_index.csv',index=False)
    return paths,pairs,np.array(gallery),np.array(probes)
