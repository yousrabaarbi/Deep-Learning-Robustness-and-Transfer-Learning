"""Benchmark metrics. Scores are cosine similarities; higher is more similar."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def threshold(y,s,far=None):
    # Conservative tie handling; reject all is always possible.
    f,t,th=roc_curve(y,s,drop_intermediate=False)
    allowed=th>-2.
    if far is None:
        return float(th[np.argmax(np.where(allowed,(t+1-f)/2,-np.inf))])
    eligible=np.where((f<=far+1e-12)&allowed)[0]
    return float(th[eligible[np.argmax(t[eligible])]])


def verify(y,s,fold,valid,clean_s=None,clean_valid=None):
    y=np.asarray(y); s=np.asarray(s); fold=np.asarray(fold); valid=np.asarray(valid,bool)
    # Invalid pairs are always rejected, including when threshold is -inf.
    effective=np.where(valid,s,-2.)
    rows=[]
    for k in np.unique(fold):
        tr=fold!=k; te=~tr
        if len(np.unique(y[tr]))<2: raise ValueError('Need both classes in training folds')
        cs=s if clean_s is None else np.asarray(clean_s)
        cv=valid if clean_valid is None else np.asarray(clean_valid,bool)
        base=np.where(cv,cs,-2.)
        # Fit on training folds only; -2 is below all genuine cosine scores.
        thresholds={'condition':threshold(y[tr],effective[tr]),
                    'fixed_clean':threshold(y[tr],base[tr]),
                    'condition_far001':threshold(y[tr],effective[tr],.001),
                    'fixed_clean_far001':threshold(y[tr],base[tr],.001)}
        for mode,th in thresholds.items():
            pred=valid[te] & (s[te]>=th); yy=y[te].astype(bool)
            rows.append(dict(fold=int(k),calibration=mode,threshold=th,
                accuracy=float(np.mean(pred==yy)),tar=float(pred[yy].mean()),
                far=float(pred[~yy].mean()),n=int(te.sum()),n_pos=int(yy.sum()),
                n_neg=int((~yy).sum()),coverage=float(valid[te].mean())))
    df=pd.DataFrame(rows)
    out={'auc':float(roc_auc_score(y,effective)), 'pair_coverage':float(valid.mean()),
         'auc_detected':float(roc_auc_score(y[valid],s[valid])) if len(np.unique(y[valid]))==2 else np.nan}
    for mode,g in df.groupby('calibration'):
        for m in ['accuracy','tar','far']:
            out[f'{mode}_{m}']=float(g[m].mean())
        out[f'{mode}_accuracy_se']=float(g.accuracy.std(ddof=1)/np.sqrt(len(g)))
    return out,df


def identify(g,q,targets,gvalid,qvalid):
    # All enrolled candidates are held fixed; invalid enrollment cannot win.
    gvalid=np.asarray(gvalid,bool); qvalid=np.asarray(qvalid,bool); targets=np.asarray(targets)
    scores=q@g.T; scores[:,~gvalid]=-np.inf
    top=scores.argmax(1); correct=(top==targets)&qvalid&gvalid[targets]
    eligible=qvalid&gvalid[targets]
    return dict(rank1=float(correct.mean()),id_coverage=float(eligible.mean()),
                rank1_detected=float(correct[eligible].mean()) if eligible.any() else np.nan),correct,scores.max(1)


def paired_bootstrap(a,b,seed=0,n=2000):
    """Paired bootstrap for one probe per identity; result b-a in proportion units."""
    a=np.asarray(a,float); b=np.asarray(b,float); d=b-a
    rng=np.random.default_rng(seed); vals=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(n)])
    return float(d.mean()),*map(float,np.quantile(vals,[.025,.975]))
