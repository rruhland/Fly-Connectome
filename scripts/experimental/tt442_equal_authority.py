"""Disentangle calibrated task direction from a larger command amplitude in TT442."""
from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
from time import process_time

import numpy as np

from . import tt442_task_transport as t
from .tt4_transfer_trial import _hash,_read,_write

ROOT=t.ROOT
PLAN=ROOT/'equal-authority-plan.json'
OUT=ROOT/'equal-authority.json.gz'
ORIG=t.Actor
R=(10229,8133,11189,8613)


class Diagnostic(ORIG):
    def command(self,x,q,ref,stride,lower,upper):
        prior=self.prev_q
        u,k,p=t.T.old.Feedback.command(self,x,q,ref,stride,lower,upper)
        if (x is None or not self.latched or self.when is None or self.t-self.when>=35
            or not(-1.62<x[1]<-.64 and x[4]<-.90)):
            return u,k,p
        copy,des,d,w,source=self.motion.effects(x,q)
        if not w:return u,k,p
        lo=np.maximum(-.58,np.maximum(-.80-u[:5],(lower[:5]-ref[:5])/stride[:5]-u[:5]))
        hi=np.minimum(.58,np.minimum(.80-u[:5],(upper[:5]-ref[:5])/stride[:5]-u[:5]))
        reach=self.motion.convert(q,prior,ref,self.home,u[:5],des,copy,lo,hi)
        target=float(np.linalg.norm(reach))
        a,b=0.,80.
        for _ in range(20):
            mid=(a+b)/2.;trial=np.clip(mid*copy,lo,hi)
            if np.linalg.norm(trial)<target:a=mid
            else:b=mid
        mv=np.clip((a+b)*.5*copy,lo,hi)
        out=u.copy();out[:5]+=mv
        self.transport.append(dict(tick=self.t,latent_requested_authority=target,achieved_copy_authority=float(np.linalg.norm(mv)),
                                   achieved_increment=mv.tolist(),body_key_dist=d))
        return out,k,p


def run_case(case):
    begin=process_time()
    b=t.incoming_prefix(case,t.BASE[case['id']])
    with patch.object(t,'Actor',Diagnostic):
        arm=t.brief(case,b,'copy-equal-authority')
    returned=dict(id=case['id'],case=case,arm=arm,process_cpu_s=process_time()-begin)
    return returned


def seal():
    if PLAN.exists():return _read(PLAN)
    d=t.seal();sample=[next(a for a in d['same_reached_cases'] if a['id']==i) for i in R]
    p=dict(source_protocol=_hash(t.PLAN),earlier_trial=_hash(t.OUT),diagnostic_source=_hash(Path(__file__)),cases=sample,
           note='Postselected the two physical newly earned gains and the two paid-protection losses of the registered transport. '
                'Copy receives the same instantaneous correction norm as the mathematical transport would request under the '
                'same present public pose and rails (when feasible), but not the transported direction. No change to action '
                'policy or independent held gate, not a natural transfer panel. One actual alternative branch per case.')
    _write(PLAN,p);return p


def run(cores):
    p=seal()
    if p['source_protocol']!=_hash(t.PLAN) or p['earlier_trial']!=_hash(t.OUT) or p['diagnostic_source']!=_hash(Path(__file__)):
        raise ValueError('Diagnostic trace changed')
    ctx=get_context('spawn')
    have=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),rows=[])
    if have['protocol']!=_hash(PLAN):raise ValueError('Changed original scope')
    done={x['id']:x for x in have['rows']}
    with ctx.Pool(len(cores),initializer=t.wrap,initargs=(tuple(cores),ctx.Value('i',0))) as P:
        for r in P.imap_unordered(run_case,[v for v in p['cases'] if v['id'] not in done],chunksize=1):
            i=r['id'];done[i]=r
            have['rows']=[done[c['id']] for c in p['cases'] if c['id'] in done]
            _write(OUT,have)
            a=r['arm'];g=a['edits'];n=np.array([x['achieved_copy_authority']/max(.001,x['latent_requested_authority']) for x in g])
            print('TT442 equal rate norm copy',i,a['paid'],a['answer'],'median matched authority fraction',
                  np.median(n) if len(n) else None,flush=True)
    return have


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--cores',type=int,nargs='+',default=[2,4]);p=a.parse_args()
    run(p.cores)
