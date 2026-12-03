"""One forward-drive repair of the physically tried TT429 active block."""

from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt429_effect_feedback as b, tt429_block_practice as p
from .tt4_transfer_trial import _hash,_read,_write

PLAN=b.ROOT/'height-repair-plan.json'
TAPE=b.ROOT/'height-repair.json.gz'
WEIGHT=2.40
VERTICAL_DEADBAND=.006
FORWARD_ONLY=np.array([p.ACTIVE[0],0.])


def seal():
    if PLAN.exists():
        d=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in d['pins'].items()):raise ValueError('Frozen physical repair inputs changed')
        return d
    base=p.seal();prior=_read(p.RESULT); ids={x['id'] for x in prior['cases']}
    if len(ids)!=4:raise ValueError('Requires all original paired body observations')
    source_ids=set(p.sources())-ids-{s['release'] for s in base['calibration']}
    population=[z for z in _read(b.CENSUS)['cases'] if z['release'] in source_ids and z['touched']]
    new=[]
    for pay in (False,True):
        for s in (-1,1):
            pool=[z for z in population if z['release'] not in ids and z['paid']==pay and s*z['public_projected_audit_only'][0]>0]
            a=min(pool,key=lambda v:v['leg']+.40*((v['public_projected_audit_only'][0]-s*.075)/.1)**2
                      +.40*((v['public_projected_audit_only'][1]-1.05)/.10)**2)
            ids.add(a['release']);new.append(a)
    d=dict(pins={str(x):_hash(x) for x in (Path(__file__),p.PLAN,p.RESULT,p.MODEL,b.CENSUS)},original=base['physical'],
           new=new, prior_same_motion='unchanged recorded baseline and original played two-arm feasibility where available',
           forward_mps=float(FORWARD_ONLY[0]),additional_upward_drive_mps=0.,vertical_error_weight=WEIGHT,
           height_deadband_m=VERTICAL_DEADBAND,
           criterion='A single directional repair, no gain search. Physical powered legal return repeats across distinct source '
           'receptions and previously paid controls before any independent whole-game panel. If weak, close without more tuning.')
    _write(PLAN,d);print('TT429 one fixed repair plus separate practice starts',
        [(x['release'],x['leg'],x['paid']) for x in new],flush=True);return d


def solve(effect,key,jacobian,target,ref,stride,lower,upper):
    H=np.zeros((8,10));H[:5,:5]=jacobian;H[5:,5:]=jacobian[:3]
    scale=b.TASK_SCALE.copy();scale[[2,7]]/=WEIGHT
    M=(H@effect.act.T)/scale[:,None];y=(target-H@effect.anchor(key))/scale
    lo=np.maximum(-.8,(lower[:5]-ref[:5])/stride[:5])
    hi=np.minimum(.8,(upper[:5]-ref[:5])/stride[:5])
    gram=M.T@M+.055*np.eye(5)
    u=np.clip(np.linalg.solve(gram,M.T@y),lo,hi)
    # Reallocate current control across feasible axes while respecting the same signed stock caps.
    eta=1./np.linalg.norm(gram,ord='fro')
    for _ in range(4):
        u=np.clip(u+eta*(M.T@y-gram@u),lo,hi)
    return u


class CenterHeld(p.Block):
    def command(self,x,q,ref,stride,lo,hi):
        self.clock+=1
        blade=b.blade_values(self.body,q)
        prior,key,phase=self.base.command(x,q,ref,stride,lo,hi)
        older=self.q_history[0] if self.q_history else q
        self.q_history=(self.q_history+[q.copy()])[-2:]
        rate=(q-older)/(2*b.DT); last_x=self.last_x;self.last_x=x
        if x is not None and (x[4]>.60 or x[1]<-1.77 or x[1]>.35):self.steady=None
        if self.steady is None and b.coherent_approach(x,last_x) and phase==-1:
            k=np.r_[b.relative_key(x,last_x,blade),x[0]/.22]
            dist=np.linalg.norm(self.model['support']-k,axis=1)/np.sqrt(len(k))
            if float(dist.min())<.47:
                self.steady=(np.clip(k@self.model['normals'],[-.27,.20],[.27,.49]),self.clock)
        if self.steady is None or x is None or x[4]>-.90 or self.clock-self.steady[1]>33:return prior,key,phase
        before=x if last_x is None else last_x
        k=np.r_[b.relative_key(x,before,blade),x[0]/.22]
        widths=p.RADIUS.copy();widths[2]=VERTICAL_DEADBAND
        target=b.request(x,blade,k@self.model['registration'],self.steady[0],float(self.model['depth']),
                         FORWARD_ONLY,widths,p.GAINS)
        desired=solve(self.effect,b.state_key(self.home,q,rate,ref),b.blade_jacobian(self.body,q),target,ref,stride,lo,hi)
        u=prior.copy();u[:5]=(1.-p.BLEND)*prior[:5]+p.BLEND*desired
        u=np.clip((np.clip(ref+stride*u,lo,hi)-ref)/stride,-.8,.8)
        self.used+=1;diff=float(np.max(np.abs(u-prior)));self.changes.append(diff)
        self.loads.append(dict(clock=self.clock,normalized_signed_change=diff,actual_paddle=blade.tolist(),
                               desired_effect=target.tolist(),command=u.tolist(),body_rate=rate.tolist(),public=x.tolist()))
        return u,key,phase


def physical_repair():
    a=seal();prior={x['id']:x for x in _read(p.RESULT)['cases']}
    d=_read(TAPE) if TAPE.exists() else dict(protocol=_hash(PLAN),cases=[])
    if d['protocol']!=_hash(PLAN):raise ValueError('Would append a changed learned block')
    with np.load(p.MODEL) as z:m=dict(z)
    givens=p.sources()
    with p.physical() as (sim,res),patch.object(p,'Block',CenterHeld):
        for scope in ('original','new'):
            for q in a[scope]:
                i=q['release'];t=q['cue_clock']
                if any(x['id']==i for x in d['cases']):continue
                start=process_time();c,r=givens[i]
                obs=next(w for w in r['placements']['delivered'] if w['leg']==q['leg'])
                snap=p.snapshot(sim,res,c,r,[t])[t]
                z=p.branch(sim,res,snap,r,obs,q,m,True);z['mode']='height-held-forward'
                own=bool(obs['near_landed']);answered=own and q['leg']+1 in {v['leg'] for v in r['placements']['delivered']}
                data=dict(id=i,scope=scope,leg=q['leg'],original_paid=own,original_powered=answered,
                          practice=z, old_hold_and_active=[dict(paid=v['paid'],answered=v['answered'],body=v['attained_contact_body'])
                          for v in prior[i]['arms']] if i in prior else None, cpu_s=process_time()-start)
                d['cases'].append(data);_write(TAPE,d)
                print('TT429 height-held-forward executed',scope,i,q['leg'],own,answered,'→',z['paid'],z['answered'],
                      'matched',z['incoming_matches'],'body',z['attained_contact_body'],flush=True)
    return d


if __name__=='__main__':
    p0=ArgumentParser(description=__doc__)
    p0.add_argument('stage',choices=('seal','physical'))
    if p0.parse_args().stage=='seal':seal()
    else:physical_repair()
