"""Physically acquire unused direct-joint directions on attained TT571 receives.

The body map and response matrix were calibrated from public RGB/encoders.
No native geometric or contact quantity enters Motor.  Native restored states
are training-only paid counterfactuals, never a deployed policy input.
"""
import argparse
from collections import Counter
from pathlib import Path
from time import process_time, perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt571_actuated_course as A, tt511_departure_action as geometry
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt573_new_motor_effects');PLAN=ROOT/'protocol.json'
HELD=(15222,8156,9487,11610,13731)
TRAIN=(8854,13647,4494,8431,5049)
SEED=5731901;BUDGET=.50
INTENTS=np.array([[0,0,0,0],[1,0,0,0],[-1,0,0,0],
    [0,1,0,0],[0,-1,0,0],[0,0,1,0],[0,0,-1,0],
    [0,0,0,1],[0,0,0,-1],[1,1,0,0],[-1,-1,0,0],
    [1,0,.7,0],[-1,0,-.7,0]],float)
NAMES=('zero','push+','push-','lift+','lift-','face+','face-',
       'side+','side-','push_lift+','push_lift-','push_face+','push_face-')


def seal():
    if PLAN.exists():return check()
    p=A.check();cases=p['acquisition'];byid={c['id']:c for c in cases}
    for i in (*HELD,*TRAIN):
        for mode in A.MODES:
            z=_read(A.fpath(byid[i],mode))
            if not z['scorable'] or z['target']['legal']:
                raise ValueError('Preassigned failure does not fail all three existing laws')
    practice=[dict(byid[i],lesson='uncovered_fault')for i in TRAIN]
    used=set(HELD)|set(TRAIN)
    # Actual archived long faults supplement the under-driven training roots.
    longs=[]
    for c in cases:
        if c['id'] in used:continue
        point=A.grade_record(c['origin'],c['point'])
        if point['terminal']['reason']!='long_past_endline':continue
        for r in A.roots(c['origin'],c['origin_role'],(c['point'],)):
            if r['id'] in used or r['archived']=='paid':continue
            longs.append(r)
    for width in A.WIDTHS:
        ready=sorted((r for r in longs if r['width']==width and r['id'] not in used),
            key=lambda r:(r['leg'],digest_json([SEED,'long',r['id']])))
        if ready:
            r=ready[0];practice.append(dict(r,lesson='long_fault'));used.add(r['id'])
    protected=[]
    for width in A.WIDTHS:
        ready=[]
        for c in cases:
            if c['id'] in used or c['width']!=width:continue
            z=_read(A.fpath(c,'zero'));t=z.get('target')
            if z['scorable'] and t and t['legal'] and t['powered'] and t['next_legal']:ready.append(c)
        ready.sort(key=lambda c:digest_json([SEED,'paid',c['id']]))
        if len(ready)<4:raise ValueError('Need disjoint practice and held paid controls')
        practice.extend(dict(c,lesson='paid_control')for c in ready[:2])
        protected.extend(dict(c,lesson='paid_control')for c in ready[2:4])
    held=[dict(byid[i],lesson='uncovered_fault')for i in HELD]+protected
    for group in (practice,held):
        for i,c in enumerate(group):
            c['tt571_index']=c.get('index');c['index']=i
    files=[Path(__file__),A.PLAN,A.skill.MODEL,Path(A.__file__),Path(geometry.__file__),
        geometry.body.BODY,geometry.body.actuator.board.MAP,
        *[Path(c['origin'])for c in practice+held]]
    out=dict(schema='tt573-unused-public-motor-directions-v1',seed=SEED,
        practice=practice,held=held,names=NAMES,intents=INTENTS.tolist(),budget=BUDGET,
        pins={str(f):_hash(f)for f in files},
        enrollment='Five preassigned ordinary TT571 all-three-law failures held entirely out. '
            'Five disjoint balanced all-three failures, up to one available actual long fault per width, '
            'and four actually paid-and-followed controls are practice. Four other paid controls held. '
            'Old labels choose training/evaluation enrollment only; width and release are never motor inputs.',
        actuator='Current public RGB/body response maps push/lift/face/side intentions into the joint '
            'subspace orthogonal to the two existing law changes at the attained public cue. '
            'Fixed .50 L2 signed budget, current measured encoder geometry every clock, actual '
            'reference and original clipping/slew. Smooth public closure window only. No planner, '
            'trajectory, native target, nominal return score or learned forecast selects a trial.',
        outcomes='All 13 fixed options, both signs, retained. Exact restored zero and original zero '
            'parity before using suffix clones. Count actual clipped commands, attained encoders, '
            'actual legal/current physically powered/next awards, observed later optical exit velocity. '
            'Native contact and departure diagnostics remain verifier only. Missing public velocity is absent.',
        bounds='At most 13 suffixes per practice root plus one duplicate zero per worker, cap300 '
            'controls each suffix inherited from TT571. Prefix paid once per root. No amplitude sweep. '
            'Do not open held policy execution until meaningful distinct actions and >=2 genuinely '
            'new paid practice repairs are earned. Fit/use actual outcome labels only; preservation '
            'must be demonstrated separately on held paid controls before larger enrollment.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,out);return out


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT573 pinned asset changed: {f}')
    return p


class Motor:
    def __init__(self,s,theta,old):
        self.theta=np.asarray(theta);self.trace=[]
        r=s['cut'];x,q,ref,u,prev=[np.asarray(r[k])for k in ('x','q','ref','u','prev')]
        _,_,stride,lo,hi=A.S.M.WORLD[0][1]
        D=np.column_stack([A.skill.direct(old[k],x,q,ref,stride,lo,hi,u,prev)[:5]-u[:5]
                           for k in ('paired','absolute')])
        U,sv,_=np.linalg.svd(D,full_matrices=True);self.rank=int(sum(sv>1e-5))
        self.P=np.eye(5)-U[:,:self.rank]@U[:,:self.rank].T
        self.old=D

    def __call__(self,unused,x,q,ref,stride,lo,hi,u,prev):
        if x is None or not np.all(np.isfinite(x)) or x[4]>=-.70:return u
        mapper,dyn=geometry.body.body();center,n,Jp,Jn=geometry.geometry(mapper,q)
        if n@(-np.asarray(x[3:6]))<0:n=-n;Jn=-Jn
        up=np.array([0.,0.,1.])-n*n[2];up/=max(.10,np.linalg.norm(up))
        G=np.vstack((Jp[1]/.25,Jp[2]/.25,up@Jn,Jp[0]/.25))@dyn
        H=G@self.P
        d=self.P@H.T@np.linalg.solve(H@H.T+.12*np.eye(4),self.theta)
        d*=BUDGET/max(1e-8,np.linalg.norm(d))
        gap=float(n@(np.asarray(x[:3])-center))
        strength=float(geometry.smooth((.95-gap)/.35)*geometry.smooth((gap+.08)/.18))
        send=u.copy()
        send[:5]=A.receipts.rails.limit_signed(u[:5]+d*strength,ref[:5],stride[:5],lo[:5],hi[:5])
        self.trace.append(dict(x=np.asarray(x).tolist(),q=np.asarray(q).tolist(),ref=np.asarray(ref).tolist(),
            base=np.asarray(u).tolist(),issued=send.tolist(),gap=gap,strength=strength,
            requested_delta=(d*strength).tolist(),actual_delta=(send[:5]-u[:5]).tolist(),
            old_span_dot=(self.old.T@(send[:5]-u[:5])).tolist(),calibrated_effect=(G@(send[:5]-u[:5])).tolist()))
        return send


def path(c,k):return ROOT/f"practice-{c['index']:02}-{k:02}.json.gz"


def practice(core,part,parts):
    p=check();os.sched_setaffinity(0,{core});old=_read(A.skill.MODEL)
    cpu,wall=process_time(),perf_counter();A.S.C.worker([core]);verified=False
    for c in p['practice']:
        if c['index']%parts!=part or all(path(c,k).exists()for k in range(len(NAMES))):continue
        with patch.object(A.S.M.C.core,'draw',A.DRAW),A.S.C.NEAR.local.partner.enabled([]):
            s=A.snapshot(c)
            if s is None:raise ValueError('Preassigned archived public cue is not reached')
            _write(ROOT/f"prefix-{c['index']:02}.json",dict(case=c,cut=s['cut'],prefix_cpu_s=s['prefix_s'],protocol=_hash(PLAN)))
            for k,name in enumerate(NAMES):
                f=path(c,k)
                if f.exists():continue
                if k==0:row=A.branch(c,'zero',None,{},s);trace=[]
                else:
                    motor=Motor(s,INTENTS[k],old)
                    with patch.object(A.skill,'direct',motor):row=A.branch(c,'paired',None,{'paired':None},s)
                    trace=motor.trace
                row.update(protocol=_hash(PLAN),case=c['id'],intent_index=k,intent_name=name,
                    intent=INTENTS[k].tolist(),primitive_trace=trace)
                if k==0:
                    fields=('actual_suffix','events','placements','target','public_suffix')
                    if c.get('tt571_index') is not None:
                        baseline=_read(A.fpath(dict(c,index=c['tt571_index']),'zero'))
                        same={key:digest_json(row[key])==digest_json(baseline[key])for key in fields}
                        if not all(same.values()):raise ValueError(f'Original TT571 zero differs: {same}')
                        row['old_zero_parity']=same
                    if not verified:
                        replay=A.branch(c,'zero',None,{},s)
                        same={key:digest_json(row[key])==digest_json(replay[key])for key in fields}
                        if not all(same.values()):raise ValueError('Repeated physical suffix is not exact')
                        _write(ROOT/f'restore-proof-{part}.json',dict(case=c['id'],match=same,
                            controls=len(replay['actual_suffix']),cpu_s=replay['cpu_s'],protocol=_hash(PLAN)))
                        verified=True
                _write(f,row)
                print('TT573 ACTUAL',c['index'],c['id'],c['lesson'],c['width'],name,row['scorable'],
                    row.get('target'),len(trace),flush=True)
    _write(ROOT/f'clock-{part}.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=core))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','practice'))
    a.add_argument('--core',type=int,default=1);a.add_argument('--part',type=int,default=0);a.add_argument('--parts',type=int,default=3)
    q=a.parse_args()
    if q.task=='seal':
        p=seal();print(_hash(PLAN),[(c['id'],c['width'],c['lesson'])for c in p['practice']],flush=True)
    else:practice(q.core,q.part,q.parts)
