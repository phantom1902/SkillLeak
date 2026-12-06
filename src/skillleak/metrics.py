"""Main recognition metrics from real prediction matrices or archived counts."""
import numpy as np


def from_confusion(confusion,known):
    c=np.asarray(confusion)
    if c.ndim!=2 or c.shape[0]!=c.shape[1] or (c<0).any() or not np.isfinite(c).all() or not np.equal(c,np.floor(c)).all():
        raise ValueError('Expected a square nonnegative integer confusion matrix.')
    c=c.astype(np.int64);n=c.sum(1);correct=np.diag(c)
    known=np.asarray(known,dtype=int)
    if len(np.unique(known))!=len(known) or ((known<0)|(known>=len(c))).any():raise ValueError('Invalid known-class indices.')
    seen=np.isin(np.arange(len(c)),known);result={}
    for name,mask in [('seen',seen),('unseen',~seen),('overall',np.ones(len(c),bool))]:
        present=mask&(n>0);count=int(n[mask].sum());ok=int(correct[mask].sum())
        result[name]=dict(n=count,correct=ok,accuracy=ok/count if count else None,
            mean_class_accuracy=float(np.mean(correct[present]/n[present])) if present.any() else None)
    precision_denominator=n+c.sum(0)
    f1=np.divide(2*correct,precision_denominator,out=np.zeros(len(c),float),where=precision_denominator>0)
    result['macro_f1']=float(f1.mean())
    for key,field in [('harmonic','accuracy'),('harmonic_class','mean_class_accuracy')]:
        s,u=result['seen'][field],result['unseen'][field]
        result[key]=2*s*u/(s+u) if s is not None and u is not None and s+u else None
    result['confusion']=c.tolist()
    result['per_class']={str(i):dict(n=int(n[i]),correct=int(correct[i]),accuracy=float(correct[i]/n[i])) for i in range(len(c)) if n[i]}
    return result


def evaluate(scores,labels,known,ids=None):
    scores=np.asarray(scores);labels=np.asarray(labels)
    if scores.ndim!=2 or not len(scores) or scores.shape[1]<2 or not np.isfinite(scores).all():raise ValueError('Expected finite query-by-candidate scores.')
    if labels.shape!=(len(scores),) or not np.issubdtype(labels.dtype,np.integer):raise ValueError('Labels must be one integer per query.')
    if ((labels<0)|(labels>=scores.shape[1])).any():raise ValueError('Label outside candidate set.')
    if ids is not None and (len(ids)!=len(scores) or len(set(map(str,ids)))!=len(ids)):raise ValueError('Query IDs must be unique and aligned.')
    predicted=scores.argmax(1)  # first (lowest-index) candidate wins an exact tie
    c=np.zeros((scores.shape[1],scores.shape[1]),np.int64)
    np.add.at(c,(labels,predicted),1)
    result=from_confusion(c,known)
    result['top3']=float(np.mean(np.any(np.argsort(scores,axis=1)[:,-3:]==labels[:,None],axis=1)))
    result['tie_rule']='numpy.argmax: first candidate wins an exact Top-1 tie'
    return result
