"""Secondary archive-only check. Does the early own ball say when, without saying where?"""
from collections import Counter
from pathlib import Path

import numpy as np

from .tt345_outbound_anticipation import GATES, LEAD, RIDGE, ROOT, SCALE
from .tt4_transfer_trial import _hash, _read, _write


def wgt(rows):
    n=Counter(v['release'] for v in rows)
    return np.array([1/n[v['release']] for v in rows])


def study(f):
    source=_read(f); by=source['cases']; out={}
    for g in map(str,GATES):
        def extract(rs):
            rows=[r for r in rs if (s:=r['evidence_gates'].get(g)) and s['after_actual_own_hit'] and s['before_actual_far_hit']]
            x=np.array([r['evidence_gates'][g]['x'] for r in rows]);t=np.array([r['evidence_gates'][g]['lead_s'] for r in rows]);w=wgt(rows)
            return rows,x,np.c_[t,t>=LEAD],w
        tra,u,y,w=extract(by['train']); h,v,z,a=extract(by['held']);mu=np.average(u,axis=0,weights=w)
        b=np.average(y,axis=0,weights=w); X=np.c_[np.ones(len(u)),np.clip((u-mu)/SCALE,-4,4)]
        theta=np.linalg.solve(X.T@(X*w[:,None])+sum(w)*np.diag([0.,*([RIDGE]*6)]),X.T@(y*w[:,None]))
        pred=np.c_[np.ones(len(v)),np.clip((v-mu)/SCALE,-4,4)]@theta;pred[:,1]=np.clip(pred[:,1],0,1)
        def stats(v):
            error=v-z
            return dict(time_mae_s=float(np.average(abs(error[:,0]),weights=a)),
                        at_least_210_brier=float(np.average(error[:,1]**2,weights=a)),
                        time_error_training_centered_quantiles_s=np.quantile(error[:,0],[.05,.5,.95]).tolist())
        out[g]=dict(n_train=len(tra),n_held=len(h),independent_test_releases=len({r['release'] for r in h}),
                    constant_target=b.tolist(),cue=stats(pred),prior=stats(b),actual_short_clock=sum(z[:,0]<LEAD).item(),
                    matched=[dict(release=r['release'],leg=r['later_leg'],actual_target_s=float(s),prediction_s=float(p))
                             for r,s,p in zip(h,z[:,0],pred[:,0],strict=True)])
    p=dict(analysis='Secondary timing-only question, motivated after primary failed and not a second chance at the steering gate. '
           'Exactly the same released scopes, causal observations, clipping, group weights and ridge as the primary near-plane forecast. '
           'Teacher is now seconds to actual far strike and whether at least the old TT228 reference 210ms remained. '
           'Only physically answered outcomes with a real pre-impact cue. No use in controls or new game. '
           'Near-end deadline and currently attainable reconfiguration not shown by this clock.',
           original_primary_results_sha256=_hash(f),script_sha256=_hash(Path(__file__)),gates=out)
    _write(ROOT/'exploratory-response-clock.json',p)
    for g,s in out.items():print(g,{k:v for k,v in s.items() if k!='matched'})


if __name__=='__main__':study(ROOT/'results.json')
