"""Audit whether the fixed public cue ranks genuine physical advantage."""
import numpy as np
from . import tt559_direct_transfer as D
from .tt4_transfer_trial import _read,_write,_hash

OUT=D.ROOT/"public-anchor-separation.json"


def score():
    model=_read(D.MODEL)
    A=model["lessons"];rows=[]
    for q in A:
        learner=D.F.Preference([z for z in A if z["id"]!=q["id"]])
        k=np.asarray(q['anchor'])
        j=learner.val>0.
        d=np.sqrt(np.mean(((learner.anchor-k)*D.F.ANCESTOR)**2,axis=1))
        prior=np.exp(-.5*(d/D.F.SIGMA)**2)*(d<D.F.SUPPORT)
        w=learner.gate(k)
        rows.append(dict(id=q["id"],actual_relative_value=q["value"],margin=float(prior[j].sum()-prior[~j].sum()),
            normalized_margin=float(prior[j].mean()-prior[~j].mean()),licensed=w is not None,
            independent_positive_near=int(np.sum((d<D.F.SUPPORT)&j)),independent_zero_near=int(np.sum((d<D.F.SUPPORT)&~j)),
            nearest_demonstration_is_a_real_gain=bool(j[int(np.argmin(d))])))
    def rank(k):
        x=[q[k]for q in rows if q["actual_relative_value"]>0]
        y=[q[k]for q in rows if q["actual_relative_value"]==0]
        a=np.asarray(x)[:,None]-np.asarray(y)
        return dict(n=len(x)*len(y),greater=int(np.sum(a>0.)),equal=int(np.sum(a==0.)),auc=float(np.mean((a>0.)+.5*(a==0.))))
    _write(OUT,dict(checkpoint_sha256=_hash(D.MODEL),threshold_margin=1.05,licensed=sum(r["licensed"]for r in rows),
        held_raw=rank("margin"),held_balanced_class_count=rank("normalized_margin"),rows=rows,
        note="Archive-only diagnostic against actual lesson advantage. Every tested release omitted from both neighbor banks. Balanced per-class means correct only the one-row leave-out imbalance. No deployment policy or threshold changed."))


if __name__=="__main__":score()
