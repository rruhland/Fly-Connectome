"""Early absolute native joint capture beam, then a separately optimized forward launch."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.stats import qmc

from . import (tt336_exact_later_repertoire as prev, tt337_synergy_candidates as shared,
               tt326_supported_left_course as t)
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt343_capture_launch')
PLAN=ROOT/'protocol.json'
RESULT=ROOT/'results.json'
G=t.g
MP=G.MP
H=MP.HORIZON
DT=1/60.
BEAM=12
KEEP=4
LEASE=4
CPU=.95
INBOARD=.063
HELD=((12055,17),(5766,5))


def sealed():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('TT343 sealed inputs changed')
        return p
    a=prev.checked()
    cases=[v for v in a['cases'] if (v['release'],v['leg']) in ((11302,8),(4213,3),(8030,7))]
    test=Path(t.old.checked()['baselines']['ordinary']['entry']); d,r,c=prev.archived(test,12799)
    o=prev.offers(r)[7]
    cases.append(dict(source=str(test),release=12799,leg=7,expect=t.arrival(r['events'],o),class_='paid_control',
                      card=c,shot=r['shot'],ancestor=str(t.old.SOURCE),cap=17))
    pins={prev.PLAN,prev.ROOT/'physical-audit.json.gz',Path(__file__),Path(shared.__file__),
          Path(MP.__file__),Path(shared.isolated.__file__),Path(t.old.driver.__file__),Path(t.old.driver.__file__).with_name('tt316_exact_far_drive.cpp'),
          G.COURSE.OPTIC,t.OP.ATLAS,t.OP.ROUTES}
    for v in cases:
        p=Path(v['ancestor']);pins.update((p,G.weights(p),Path(v['source'])))
    p=dict(pins={str(f):_hash(f) for f in sorted(pins)},cases=cases,held_reserve=HELD,
        shape='Two absolute motor reference knots from bounded low-discrepancy signed coordinates and current achieved joint state. '
              'Separate capture beam (two stages of 12 shorter rollouts) from one 12-row launch-rate proposal and four finalists '
              'confirmed under both time-consistent camera fits on the full physical outbound. Recheck chosen path every four ticks. '
              'No fixed elbow assignment, stroke/outgoing demonstration, true field state or native labels supplied to the actor.',
        public_gate='Only after antecedent official own score, one early attempt after two fresh mutually consistent actual optical fits '
                    'and at 0.13-0.35 simulated seconds before current near-plane arrival estimate. Reject stale phase/bounce '
                    'disagreement and any currently admitted stock legal option; preserve stock state on every rejection. '
                    'No optimizing staled placement, no inflating reward for nominal rim proximity alone.',
        limits=dict(short_candidates=BEAM,conditional_launch_candidates=BEAM,finalists=KEEP,action_lease=LEASE,search_cpu_target=CPU),
        inference='This is deterministic feasibility on already explored physical source balls, not held. Compare to exact recorded '
                  'original arrival and all issued controls. Returned through physique, native scored landing and a powered legal '
                  'answer decide advance, while already paid controls must be preserved. No interphase restart or threshold sweeps.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT343 roster',[(v['release'],v['leg']) for v in cases],flush=True)
    return p


def coherent(tick, pack, x):
    if len(pack)!=2 or x is None or x[4]>=-.9 or x[1]>=-.36 or x[1]<=-1.35:
        return False,None
    a,b=pack[0][0],pack[1][0];clock=tick*DT; gap=b.time-a.time
    if not DT<=gap<=.080 or clock-b.time>.026 or bool(a.bounced)!=bool(b.bounced):
        return False,None
    p,v=a.advance(clock); q,w=b.advance(clock)
    if (not np.isfinite(np.r_[p,v,q,w]).all() or np.linalg.norm(p-q)>.049 or np.linalg.norm(v-w)>1.15 or
            (v[2]<-.20 and p[2]<.752 and (q[2]>.781 or w[2]>.08))):
        return False,None
    eta=(-1.48-x[1])/x[4]
    return bool(.13<=eta<=.350),float(eta)


def goals(first, near, finish, cap, low, high, k1, k2):
    steps=np.zeros((H,len(first)));t0=0.;q0=first
    for end,q1 in ((k1,near),(k2,finish),(H,finish)):
        n=end-int(t0)
        v=np.clip(q1-q0,-cap*n*.73,cap*n*.73)
        z=np.linspace(1/n,1,n)
        ease=z*z*(3-2*z)
        steps[int(t0):end]=np.clip(q0+ease[:,None]*v,*[low,high])
        q0=steps[end-1];t0=end
    return steps


def propose(ref,lo,hi,cap,k1,k2):
    z=qmc.Sobol(10,scramble=True,seed=34304).random_base2(4)[:BEAM].reshape(BEAM,2,5)*2.-1
    knobs=np.stack((np.repeat(ref[None,:],BEAM,axis=0),np.repeat(ref[None,:],BEAM,axis=0)),axis=1)
    knobs[:,:,:5]+=z*cap[None,None,:5]*np.array([k1,k2])[None,:,None]*.66
    return np.clip(knobs,lo,hi)


def capture_quality(h):
    label=np.array([100.,0.,0.])
    if not np.isfinite(h[:10]).all():return label
    dist=h[1:4]-h[4:7]; n=np.array(h[7:10]); n/=max(.001,np.linalg.norm(n))
    plane=float(dist@n); rad=float(np.linalg.norm(dist-plane*n))
    disk=np.hypot(max(0.,abs(plane)-.022),max(0.,rad-INBOARD))
    return np.array([disk+.22*rad,float(rad),float(plane)])


def snapshot(a):
    wrapper=vars(a).pop('step',None)
    try:
        r=shared.isolated.Fork(a,a.priors.online)
        r.sync_from(a)
        return r
    finally:
        if wrapper is not None:a.step=wrapper


def predict(fork, reference, packet, paths, *,long=False):
    f,spin=packet
    engine=fork.other.engine
    engine.latest=f
    class Camera:
        filter=shared.FrozenRotation(spin)
    engine.tracker=Camera()
    engine.bounced=bool(f.bounced)
    if not engine.sync():return None
    cap=H+(MP.TAIL if long else 0)
    n=len(paths)
    full=np.ascontiguousarray([MP.tail(r,cap) for r in paths])
    approach=np.full((n,19),np.nan)
    feedback=np.zeros((n,9))
    _,out=engine.predict.trajectories(full,MP.AIM,H*DT,feedback=feedback,approaches=approach)
    gain=np.array([capture_quality(h) for h in approach])
    summary=[]
    for value,x,hit,ap in zip(out,feedback,approach,gain,strict=True):
        c=bool(np.isfinite(hit[18]) and hit[18]==1 and x[1]>0)
        rail=float(x[8]) if c else None
        y=float(x[3]) if c else None
        d=float(x[4]) if c else None
        ok=bool(c and rail<INBOARD and abs(hit[8])>=.55 and y>1.05 and np.isfinite(value[0]))
        summary.append(dict(approach_cost_m=float(ap[0]),candidate_radial_nearest_m=float(ap[1]),plane_m=float(ap[2]),
                            nominal_contact=c,nominal_contact_radius=rail,exit_y=y,exit_z=d,
                            nominal_legal=bool(np.isfinite(value[0])),nominal_success=ok,
                            model_outcome=[float(v) if np.isfinite(v) else None for v in value[:10]]))
    return summary


def launch_variants(paths,cap,lo,hi,k2):
    phases=np.clip((1+np.arange(H)-(k2-5))/7.,0.,1.)
    z=qmc.Sobol(5,scramble=True,seed=34345).random_base2(4)[:BEAM]*2.-1.
    routes=[]
    for i,n in enumerate(z):
        a=paths[i%len(paths)].copy()
        # Third, independent end-rate knot. Leave early approaches exactly as selected.
        a[:,:5]+=phases[:,None]**2*n[None,:]*cap[:5]*3.7
        routes.append(np.clip(a,lo,hi))
    return routes


def search(actor,ref,pack,tick,eta):
    started=process_time()
    limit=actor.engine.twin
    ids=actor.engine.actuators
    lo,hi=(limit._joint_low[ids],limit._joint_high[ids])
    cap=.8*limit._joint_increments[ids]*actor.engine.predict.micro
    k2=int(np.clip(round(eta/DT),8,H-2));k1=max(3,k2//2)
    f=snapshot(actor)
    result=dict(tick=tick,eta=eta,frames=[x[0].time for x in pack],rounds=[])
    try:
        seed=propose(ref,lo,hi,cap,k1,k2)
        def paths(z):
            return [goals(ref,a,b,cap,lo,hi,k1,k2) for a,b in z]
        def check(name,u,p):
            ans=predict(f,ref,p,u,long=name.startswith('launch') or name.startswith('verify'))
            result['rounds'].append(dict(phase=name,results=ans,cpu_s=process_time()-started))
            return ans
        arr=paths(seed)
        q=check('capture_initial',arr,pack[-1])
        if q is None:return None,result
        best=np.argsort([x['approach_cost_m'] for x in q])[:KEEP]
        pool=seed[np.resize(best,BEAM)].copy()
        z=qmc.Sobol(10,scramble=True,seed=34322).random_base2(4)[:BEAM].reshape(BEAM,2,5)*2.-1.
        pool[:,:,:5]+=z*cap[None,None,:5]*np.array([k1,k2])[None,:,None]*.33
        arr2=arr+[v for v in paths(np.clip(pool,lo,hi))]
        q2=check('capture_refine',arr2[BEAM:],pack[-1])
        if q2 is None:return None,result
        best=np.argsort([x['approach_cost_m'] for x in q+q2])[:KEEP]
        if process_time()-started>=CPU:
            result['reason']='search_cpu_before_launch';return None,result
        launch=launch_variants([arr2[i] for i in best],cap,lo,hi,k2)
        q3=check('launch_forward',launch,pack[-1])
        if q3 is None:return None,result
        i=[j for j in sorted(range(len(launch)),key=lambda j:(-q3[j]['exit_y'],q3[j]['approach_cost_m'])
                              if q3[j]['nominal_success'] else (100.,q3[j]['approach_cost_m'])) if q3[j]['nominal_success']][:KEEP]
        if not i or process_time()-started>=CPU:
            result['reason']='no_inboard_legal_launch' if not i else 'search_cpu_before_confirm'
            return None,result
        p=check('verify_aligned_earlier', [launch[j] for j in i],pack[0])
        take=next((j for j,a in zip(i,p or []) if a['nominal_success']),None)
        result['selected']=take
        result['reason']=None if take is not None else 'no_shared_inboard_legal'
        return (launch[take] if take is not None else None),result
    finally:
        result['cpu_s']=process_time()-started
        f.close()


class Teacher:
    def __init__(self,actor,j):
        self.actor=actor;self.j=j;self.count=0;self.offset=0
        self.pack=deque(maxlen=2);self.used=False;self.tries=[];self.motion=None;self.at=None;self.writes=[]
        self.guard_seen=False;self.coherent_checks=0;self.cue_when_guarded=False

    def reward(self,n):
        self.count=n
        self.offset=len(self.actor.notes)

    def step(self,k,eye,x,q,ref,base):
        shared.hypotheses(eye,k,self.pack)
        if self.count!=self.j:
            return base
        guard=any(v.get('legal_trials') or v.get('chosen') for v in self.actor.notes[self.offset:])
        self.guard_seen|=guard
        if self.motion is not None:
            elapsed=k-self.at
            if elapsed>=H or x is None or x[4]>.9:
                self.motion=None
            elif elapsed and elapsed%LEASE==0:
                same,eta=coherent(k,self.pack,x)
                allowed=False;start=process_time()
                if len(self.pack)==2 and self.pack[-1][0].time>=k*DT-.040 and x is not None:
                    fresh,_=coherent(k,self.pack,x)
                    # Same phase and geometry must hold even when remaining flight is too short for new search.
                    a,b=self.pack[0][0],self.pack[1][0]; u,_=a.advance(k*DT);v,_=b.advance(k*DT)
                    if fresh or (bool(a.bounced)==bool(b.bounced) and np.linalg.norm(u-v)<=.040):
                        f=snapshot(self.actor)
                        try:
                            path=MP.tail(self.motion[elapsed:],H)
                            z=[predict(f,ref,p,[path],long=True) for p in self.pack]
                            allowed=all(y and y[0]['nominal_success'] for y in z)
                        finally:f.close()
                self.tries.append(dict(tick=k,recheck=True,authorized=allowed,cpu_s=process_time()-start))
                if not allowed:self.motion=None
        if not self.used:
            self.coherent_checks+=1
            passes,eta=coherent(k,self.pack,x)
            self.cue_when_guarded|=passes and guard
            if passes and not guard:
                self.used=True
                self.motion,d=search(self.actor,ref,list(self.pack),k,eta)
                self.at=k
                self.tries.append(d)
        if self.motion is None:return base
        u=self.motion[k-self.at].copy()
        self.writes.append(dict(tick=k,alternate=u.tolist(),ordinary=base.tolist()))
        return u


def run_one(v):
    i,j=v['release'],v['leg']; source=Path(v['source'])
    p=ROOT/f'{i}-plan.json'; out=ROOT/f'{i}.json.gz'
    _,r0,c=prev.archived(source,i)
    setup=dict(parent=_hash(PLAN),assessment=[c],shots={str(i):v['shot']},cap=v['cap'])
    if not p.exists():_write(p,setup)
    elif _read(p)!=setup:raise ValueError('Changed physical case plan')
    original=MP.play

    def coached(*a,**kw):
        arena,player=a[0],a[10]
        actor=Teacher(player,j);step,exchange=player.step,arena.exchange
        def move(k,eye,x,q,ref,base):
            nominal=step(k,eye,x,q,ref,base)
            return actor.step(k,eye,x,q,ref,nominal)
        def ref(*a,**kw):
            z=exchange(*a,**kw)
            if any(e['kind']=='legal_return' and e['side']==1 for e in z[-1]['events']):
                n=t.audit(arena.events,opening_side=1)['learner']
                if n!=actor.count:actor.reward(n)
            return z
        with patch.object(player,'step',move),patch.object(arena,'exchange',ref):r=original(*a,**kw)
        first=next((k for k,(u,w) in enumerate(zip(r0['actions'],r['actions'])) if u!=w),None)
        limit=first if first is not None else len(r['actions'])
        events=lambda q:[z for z in q['events'] if z['time']<=limit/60+1e-8]
        pre=digest_json(events(r0))==digest_json(events(r))
        p=prev.offers(r); shot=p.get(j)
        h=t.arrival(r['events'],shot) if shot else None
        r['tt343']=dict(searches=actor.tries,requests=actor.writes,first_command_change=first,prefix_preserved=pre,
             target_incoming=h,same_actual_target=h==v['expect'],target_legal_delivery=shot is not None,
             paid=bool(shot and shot['near_landed']),answered=bool(shot and shot['near_landed'] and j+1 in p),
             touched=bool(shot and shot['near_contact']),target_touch=shot and shot['near_contact'],
             eligible_prior_feed=bool(p.get(j-1) and p[j-1]['near_landed']),
             observed_public_checks=actor.coherent_checks,actual_guard_seen=actor.guard_seen,
             coherent_cue_protected=actor.cue_when_guarded,
             abandoned=('stock_protected_coherent_cue' if actor.cue_when_guarded else 'no_time_consistent_early_public_pair') if not actor.used else None)
        if not pre or (first is not None and not actor.writes):
            raise ValueError('Observation or unaccepted branch changed actual original prefix')
        return r
    with (patch.object(MP,'play',coached),patch.object(MP,'measured_launches',lambda _: {i:v['shot']}),
          patch.object(G,'CAP',v['cap']),patch.object(G,'checked',lambda:setup),
          patch.object(G.active,'Trace',t.old.Trace),patch.object(t.OP,'portfolio',t.old.ORDINARY),
          t.old.driver.enabled()):
        G.evaluate(role='tt343-absolute',plan=p,path=out,source=Path(v['ancestor']),draw_count=1)
    r=_read(out)['rows'][0]; m=r['tt343']
    print('TT343',i,j,m['same_actual_target'],m['first_command_change'],m['touched'],m['paid'],m['answered'],
          [(z.get('reason'),round(z['cpu_s'],3),z.get('selected')) for z in m['searches']],flush=True)
    return dict(id=i,leg=j,assigned=v['class_'],tape=str(out),hash=_hash(out),cpu_s=r['runtime_cpu_s'],
                ordinary_score=[r0['score']['learner'],r0['score']['opponent']],experiment_score=[r['score']['learner'],r['score']['opponent']],**m)


def run():
    p=sealed(); rows=[]
    for v in p['cases']:
        rows.append(run_one(v))
        _write(RESULT,dict(protocol=_hash(PLAN),complete=False,rows=rows))
    _write(RESULT,dict(protocol=_hash(PLAN),complete=True,rows=rows))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('action',choices=('seal','run'));k=a.parse_args().action
    sealed() if k=='seal' else run()
