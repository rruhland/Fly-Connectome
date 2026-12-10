"""Change the tempo of an attained physical movement, not the target pose."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import tt516_tilt_trials as T
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt522_velocity_tempo')
PLAN=ROOT/'protocol.json';OUT=ROOT/'tapes';RESULT=ROOT/'results.json'
DOSES=(0.,-.22,.22)
CASES=((5562,6,'prior_tilt_gain'),(8618,1,'prior_tilt_gain'),(12979,5,'prior_tilt_gain'),
       (13562,4,'prior_tilt_failed'),(15571,3,'long_negative_tilt_gain'),(13066,3,'long_positive_tilt_gain'),
       (8657,0,'prior_tilt_spoil'),(12419,0,'prior_tilt_spoil'),(3043,0,'prior_tilt_kept'),(6483,15,'prior_tilt_kept'))

def smooth(x):
    v=np.clip(x,0.,1.);return v*v*(3.-2.*v)

def coupled_rate(u,ray,scale,ref,stride,lo,hi):
    """Exact stock bypass and one scalar bound preserve the attained increment ray."""
    if not scale:return u,0.
    d=np.sign(scale)*np.asarray(ray)
    nz=abs(d)>1.e-12
    if not np.any(nz):return u,0.
    mn=np.maximum(-.8,(lo[:5]-ref[:5])/stride[:5])
    mx=np.minimum(.8,(hi[:5]-ref[:5])/stride[:5])
    upper=np.where(d[nz]>0,mx[nz]-u[:5][nz],mn[nz]-u[:5][nz])/d[nz]
    allowed=min(abs(scale),max(0.,float(np.min(upper))))
    if not allowed:return u,0.
    out=u.copy();out[:5]+=allowed*d
    return out,float(np.sign(scale)*allowed)

class Pace:
    def __init__(self,base,past_q,elapsed):
        self.base=base;self.past=np.asarray(past_q).copy();self.elapsed=max(1,elapsed)
        self.rate=None;self.enabled=False;self.amount=0.;self.moves=[]

    def configure(self,family,amount):
        if family!='tilt':raise ValueError('Unexpected inherited paired runner method')
        self.enabled=bool(amount);self.amount=amount

    def command(self,x,q,ref,stride,lo,hi):
        u=self.base.command(x,q,ref,stride,lo,hi)
        past=self.past;dt=self.elapsed;self.past=q.copy();self.elapsed=1
        if not self.enabled:return u
        if x is not None and x[4]>.7:self.enabled=False
        dq=(q-past)/dt
        self.rate=dq if self.rate is None else .65*self.rate+.35*dq
        if not self.enabled or x is None or not -1.66 < x[1] < -.49 or x[4]>-1.10:return u
        pose,old=T.C.mapper().predict([q,past])
        along=-x[3:6]/max(.1,np.linalg.norm(x[3:6]))
        speed=float((pose[:3]-old[:3])@along*60./dt)
        gap=float(x[1]-pose[1])
        taper=smooth((.68-gap)/.22)*smooth((gap+.15)/.17)*smooth((speed-.025)/.17)
        rate=self.rate[:5]/stride[:5]
        ray=rate/max(.4,np.max(abs(rate)))
        v,actual=coupled_rate(u,ray,float(self.amount*taper),ref,stride,lo,hi)
        self.moves.append(dict(t=self.base.calls-1,optical_gap_y=gap,observed_blade_toward_mps=speed,
            attained_ray=ray.tolist(),envelope=float(taper),desired_scalar=float(self.amount*taper),
            feasible_scalar=actual,actually_issued_delta=(v-u).tolist(),nominal_u=u.tolist(),
            unchanged_nominal_target=self.base.last_target.tolist()))
        return v

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('A frozen source or algorithm changed')
        return p
    prior=T.seal();stock={q['id']:q for q in prior['cases'] if q['key'].startswith('stock/')}
    cases=[]
    for j,(i,leg,rationale) in enumerate(CASES):
        row=stock[i]
        if row['leg']!=leg or not row['has_cue']:raise ValueError('Absent or different physical approach')
        nd=list(DOSES);np.random.default_rng([522,rationale=='prior_tilt_spoil',i,leg]).shuffle(nd)
        cases.append(dict(**{k:row[k] for k in ('key','id','leg','kind','scope')},i=j,rationale=rationale,doses=nd))
    paths=[T.RULE,T.C.CORPUS,Path(__file__),Path(T.__file__),Path(T.tilt.__file__),
           T.GRADE,T.tilt.body.actuator.board.MAP,*[T.get_case(stock[i]) for i,_,_ in CASES]]
    p=dict(schema='tt522-attained-joint-motion-tempo',cases=cases,pins={str(f):_hash(f) for f in paths},
           effects=list(DOSES),maximum_controls=T.CAP,
           actuator='Keep the full instantaneous TT503 reference untouched. Nudge normalized issued controls along the current attained encoder motion with a causal one-pole history. Use a single scalar feasible clamp so no individual position/rate clipping changes this added direction. Only use when current calibrated body moves toward observed inward optical ball. Stop on visual outward or after credited receive in paired evaluation.',
           gate='Allow one single sign to advance only when it fixes >=2 different natural real misses with real powered reply and loses <=1 previously legal control, with a new extra own pay on at least one restored branch and a material >=0.12 m/s absolute native same-clock blade speed difference on >=2 targets. No magnitude refinement or scoring by predicted only. Any natural held roster must come from release-disjoint practice and hold TT516 fresh allocation sealed.')
    OUT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p

def motion(branch,t):
    center=T.origin.geometry_at(branch,t)
    a,b=(T.origin.geometry_at(branch,t-d) for d in (.014,.002))
    if center is None or a is None or b is None:return None
    return center[0],center[1],(b[0]-a[0])/.012

def motion_diff(a,b,t,x):
    p,q=motion(a,t),motion(b,t)
    if p is None or q is None:return None
    f=T.tilt.axes(np.asarray(x));s=f@(q[0]-p[0]);v=f@(q[2]-p[2])
    return dict(local_center_delta_m=s.tolist(),local_velocity_delta_mps=v.tolist(),
                stock_world_blade_velocity=p[2].tolist(),changed_world_blade_velocity=q[2].tolist(),
                normal_delta_deg=float(np.degrees(np.arccos(np.clip(abs(p[1]@q[1]),0.,1.)))))

def compare(a,b,cut):
    r=T.compare(a,b)
    before=a['target_contact'];after=b['target_contact']
    # Native clocks only for the post-execution mechanical audit.
    r.update(stock_touch_time=None if before is None else before['time'],
        changed_touch_time=None if after is None else after['time'],
        delta_touch_ms=None if before is None or after is None else 1000*(after['time']-before['time']),
        at_stock_contact=None if before is None else motion_diff(a,b,before['time'],cut['x']),
        at_changed_contact=None if after is None else motion_diff(a,b,after['time'],cut['x']),
        actual_contact_location_delta_m=None if before is None or after is None else
        (np.asarray(after['location'])-before['location']).tolist(),
        requested_clocks=sum(abs(g['desired_scalar'])>.02 for g in b['moves']),
        material_clocks=sum(max(abs(np.asarray(g['actually_issued_delta'])))>.025 for g in b['moves']),
        constrained_clocks=sum(abs(g['desired_scalar'])>.02 and
                               abs(g['feasible_scalar'])<.5*abs(g['desired_scalar']) for g in b['moves']))
    return T.C.servo.util.normalize(r)

def file(c):return OUT/(str(c['i']).zfill(2)+'.json.gz')

def collect(c):
    w=T.WORK_STOCK[c['key']];cut=w['receipt'][c['leg']]['cut'];original_clone=T.tilt.clone
    with patch.object(T.M.C.core,'draw',T.family_law(w)),T.C.NEAR.local.partner.enabled([]):
        s=T.prepare(w,c)
        def adapt(inner):
            return Pace(original_clone(inner),cut['previous_q'],cut['t']-cut['previous_tick'])
        with patch.object(T.tilt,'clone',adapt):
            branches=[T.branch(w,c,s,d) for d in c['doses']]
    z=next(v for v in branches if not v['amount'])
    source=T.get_case(next(p for p in T.seal()['cases'] if p['key']==c['key']))
    old=next(q for q in _read(source)['branches'] if not q['amount'])
    if any(z[k]!=old[k] for k in ('events','public','placements','target','next_own','incoming')):
        raise ValueError('New zero path failed exact archived actuator/events/placements/public parity')
    A=[compare(z,b,cut) for b in branches if b['amount']]
    r=dict(case=c,cut=cut,stock_hash=w['physical_hash'],zero_reference=str(source),zero_sha256=_hash(source),
           prefix_cpu_s=s['prefix_cpu_s'],branch_cpu_s=sum(v['cpu_s'] for v in branches),
           prefix_actions=w['actions'][:s['t']],branches=branches,comparisons=A)
    _write(file(c),r)
    return {k:r[k] for k in ('case','prefix_cpu_s','branch_cpu_s','comparisons')}

def summary(P):
    N=[];survivors=[]
    for dose in DOSES[1:]:
        B=[(a['case'],r) for a in P for r in a['comparisons'] if r['amount']==dose and r['same_incoming']
           and r['stock'] is not None and r['alt'] is not None]
        counts=Counter();hit=[];loss=[];streak=[];motion_rows=[];clipping=Counter()
        for case,r in B:
            i=case['id'];counts[f"{int(r['stock'])}→{int(r['alt'])}"]+=1
            counts['before_paid']+=bool(r['stock']);counts['after_paid']+=bool(r['alt'])
            counts['before_powered']+=r['stock_power'];counts['after_powered']+=r['alt_power']
            counts['before_following_pay']+=r['stock_next'];counts['after_following_pay']+=r['alt_next']
            hit.extend([i] if r['stock']==0 and r['alt_power'] else [])
            loss.extend([i] if r['stock']==1 and r['alt']==0 else [])
            streak.extend([i] if r['stock']==0 and r['alt_next'] else [])
            m=r['at_stock_contact']
            if m is not None:motion_rows.append([i,m['local_velocity_delta_mps'][2]])
            clipping.update({k:r[k] for k in ('requested_clocks','material_clocks','constrained_clocks')})
        admitted=len(set(hit))>=2 and len(loss)<=1 and bool(streak) and sum(abs(d)>=.12 for _,d in motion_rows)>=2
        if admitted:survivors.append(dose)
        N.append(dict(dose=dose,settled_exact=len(B),scores=dict(counts),power_rescues=hit,paid_spoils=loss,
            power_rescues_with_next_pay=streak,kinematics_same_native_clock_approach_delta=motion_rows,
            request_actual_clamp_counts=dict(clipping),gate=admitted))
    return dict(rows=N,admitted=survivors)

def run(cores):
    p=seal();Q=p['cases'];J=[c for c in Q if not file(c).exists()]
    if J:
        with get_context('spawn').Pool(len(cores),initializer=T.init,initargs=(tuple(cores),)) as W:
            for r in W.imap_unordered(collect,J,chunksize=1):
                print('TT522',r['case']['id'],[(v['amount'],v['stock'],v['alt'],v['alt_next'],
                      v['material_clocks'],v['constrained_clocks']) for v in r['comparisons']],flush=True)
    R=[_read(file(c)) for c in Q];r=summary(R)
    data=dict(protocol_sha256=_hash(PLAN),**r,
        copies=[dict(case=x['case'],comparisons=x['comparisons'],sha256=_hash(file(x['case']))) for x in R],
        native_cpu_s=sum(x['prefix_cpu_s']+x['branch_cpu_s'] for x in R),zero_replayed_exact=len(R))
    _write(RESULT,data);print('TT522 accepted',r['admitted'],flush=True)
    return data

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('seal','run'))
    cli.add_argument('--cores',nargs='+',type=int,default=[2,4]);args=cli.parse_args()
    if args.stage=='seal':seal()
    else:run(args.cores)
