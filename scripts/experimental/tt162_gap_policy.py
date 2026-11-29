"""Issue one contact-gap correction on a fixed held offer using only current inputs."""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt162_causal_gap as acquisition
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import NOMINAL_NO_LOAD
from .tt37_opponent import draw
from .tt49_cumulative_memory import load_rows,identical
from .tt54_training_speedups import enabled

ROOT=acquisition.ROOT
TRIAL=ROOT/'held-physical.json.gz'
PROOF=ROOT/'independent-replay.json'
MP,SEASON,COURSE=acquisition.MP,acquisition.SEASON,acquisition.COURSE
CLIP=.155
WEIGHT=np.array([1.,1.3,1.])


def body_only(engine,plan,limits,n):
    """Forecast current issued-objective tracking, with no optical ball simulation."""
    model=engine.body_model; d=mujoco.MjData(model)
    mujoco.mj_copyData(d,model,engine.body_state)
    stride,low,high=limits; ids=engine.actuators
    before=model.actuator_forcerange.copy(); tape=MP.tail(plan,n)
    q=[d.qpos[engine.positions].copy()]
    try:
        for want in tape:
            u=acquisition.command(want,d.ctrl[ids],stride,low,high)
            step=stride*u/engine.predict.micro
            for _ in range(engine.predict.micro):
                d.ctrl[ids]=np.clip(d.ctrl[ids]+step,low,high)
                v=d.qvel[engine.dofs]/NOMINAL_NO_LOAD
                model.actuator_forcerange[ids,0]=engine.limits[:,0]*np.clip(1+v,0.,1.)
                model.actuator_forcerange[ids,1]=engine.limits[:,1]*np.clip(1-v,0.,1.)
                mujoco.mj_step(model,d)
            q.append(d.qpos[engine.positions].copy())
    finally:model.actuator_forcerange[:]=before
    return np.asarray(q)


def incoming(pv,t):
    # Short range optical estimate only. No true time of contact, spin,
    # current future image, planned target, opponent, or legal simulation.
    t=float(t)*MP.DT
    p=np.asarray(pv[:3],dtype=float)+t*np.asarray(pv[3:])*np.array([.98,.98,1.])
    p[2]-=4.905*t*t
    return p


def reduce(d):
    v=np.clip(d,-CLIP,CLIP); n=np.linalg.norm(v)
    return v*min(1.,.24/max(n,1.e-9))


def geometric_gap(geometry,q,ball):
    p,n=geometry.pose(np.asarray(q)[:5]); gap=np.asarray(ball)-p
    axial=gap@n-.024
    tangent=np.linalg.norm(gap-(gap@n)*n)
    penalty=np.sqrt((1.5*axial)**2+max(0.,tangent-.039)**2)+.20*tangent
    return penalty,n,tangent,axial


def option(engine,geom,atlas,pv,q,ref,ordinary,limits):
    h=acquisition.horizon(pv)
    f=acquisition.feature(dict(q=q,rate=engine.rate,reference=ref,span=h))
    matrix,cover=atlas.at(f)
    if not any(d is not None and d<=1.7 for d in cover):
        return np.zeros(5),dict(span=h,support=cover,reason='unfamiliar')
    sample=range(max(8,h-2),h+8); stock=body_only(engine,ordinary,limits,max(sample))
    # The short data-measured force-limited response can grow before the
    # identification clock and decay when the small reference bias is lifted.
    def influence(t):return matrix*min(1.,t/h)*max(.43,1.-.095*max(0,t-h-3))
    possible=[np.zeros(5)]
    possible += [p*z*s for p in acquisition.AXES if cover[int(np.argmax(p))] is not None
                 and cover[int(np.argmax(p))]<=1.7 for z in (.07,.14) for s in (-1.,1.)]
    for t in sample:
        plan=stock[t,:5]; body,normal,J,Dn=geom.pose(plan,jacobian=True)
        d=incoming(pv,t)-(body+.024*normal)
        local=influence(t); A=J@local; A2=Dn@local
        x=A.T @ (WEIGHT*d)
        K=A.T@(WEIGHT[:,None]*A)+.0036*np.eye(5)+.015*A2.T@A2
        v=np.linalg.solve(K,x); v[4]=0.
        possible.extend((reduce(v),reduce(.65*v)))
    offsets=(np.zeros(3),np.array([.004,0.,.007]),np.array([-.004,0.,-.007]))
    store=[]
    for v in possible:
        bytime=[]; faces=[]
        for t in sample:
            q0=stock[t,:5]; q1=q0+influence(t)@v
            # No guarantee of legality, only geometric flight-to-face distance.
            allgap=[geometric_gap(geom,q1,incoming(pv,t)+off) for off in offsets]
            n0=geom.pose(q0)[1]; n1=allgap[0][1]
            normal_shift=np.linalg.norm(n1-n0)
            cost=max(g[0] for g in allgap)+.047*normal_shift+.012*np.linalg.norm(v)
            bytime.append(float(cost));faces.append(float(normal_shift))
        i=int(np.argmin(bytime)); store.append((bytime[i],list(sample)[i],faces[i]))
    best=int(np.argmin([z[0] for z in store])); gain=store[0][0]-store[best][0]
    note=dict(span=h,support=cover,estimated_geometric_gain_m=float(gain),nominal_gap_m=store[0][0],
              estimated_new_gap_m=store[best][0],near_clock=store[best][1],
              predicted_normal_change=store[best][2],proposal_count=len(possible))
    if gain<.012 or store[best][0]>.112 or store[best][2]>.24:
        return np.zeros(5),note|dict(reason='small gain or unstable face')
    return possible[best],note|dict(reason='issued geometric target')


class Actor(SEASON.Player):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        stock=self.priors.keep
        def keep(*p,**k):
            self.leg+=1
            return stock(*p,**k)
        self.priors.keep=keep

    def begin(self):
        super().begin(); self.leg=0; self.acted=None; self.public=[]

    def step(self,tick,eye,x,q,ref,base):
        ordinary=super().step(tick,eye,x,q,ref,base)
        if self.leg==self.ordinal and self.acted is None and acquisition.admit(x):
            elapsed=tick-self.tick
            plan=(self.best[elapsed:] if self.best is not None and 0<=elapsed<self.lease else np.asarray([ordinary]))
            if self.use:
                v,note=option(self.engine,self.geometry,self.atlas,x,q,ref,plan,self.limits)
            else:
                v=np.zeros(5);note=dict(span=acquisition.horizon(x),reason='baseline only')
            self.acted=dict(tick=tick,pv=x.tolist(),q=q.tolist(),rate=self.engine.rate.tolist(),
                            reference=ref.tolist(),requested_offset=v.tolist(),**note)
        if self.acted is None:return ordinary
        age=tick-self.acted['tick']; h=self.acted['span']
        if age<=h+4:
            point,normal=self.geometry.pose(q[:5]);self.public.append(dict(tick=tick,center=point.tolist(),q=q.tolist(),
                                     pv=None if x is None else x.tolist(),reference=ref.tolist()))
        if self.leg!=self.ordinal or not 0<=age<h+4 or (x is not None and x[4]>.9):return ordinary
        a=ordinary.copy();a[:5]+=acquisition.gains(age,h)*np.asarray(self.acted['requested_offset'])
        return a


def checkpoint(filename):
    with np.load(filename.with_suffix('').with_suffix('.npz')) as f:
        return int(f['serial']),load_rows(filename)


def historical_bank(source,index):
    p=acquisition.prior; k=(index//12)*12
    base=p.LAST if k==0 else p.ROOT/f'live-{k:02d}.json.gz'
    nxt=p.ROOT/f'live-{k+12:02d}.json.gz'
    if not nxt.exists() and k+12==len(source['rows']):nxt=acquisition.SOURCE
    serial,before=checkpoint(base); final_serial,after=checkpoint(nxt)
    sizes=[source['rows'][i]['planner'].get('credited_fragments',0) for i in range(k,k+12)]
    n=sum(sizes)
    if n>=768 or final_serial!=serial+12:
        raise ValueError('Motor history outside exact reconstructable capacity')
    out=deque(before,maxlen=768)
    if n:
        if not all(identical(x,y) for x,y in zip(before[n:],after[:-n],strict=True)):
            raise ValueError('Reconstructed motor bank loses overlap')
        out.extend(after[-n:][:sum(sizes[:index-k])])
    return serial+(index-k),out


def run(limit=None):
    plan=acquisition.checked(); d=_read(acquisition.PRACTICE); fit=_read(acquisition.FIT)
    if not (d['complete'] and fit['source']==_hash(acquisition.PRACTICE) and fit['summary']['gate']):
        raise ValueError('No release-held dynamic response to offer the real plant')
    source=_read(acquisition.SOURCE); a=_read(TRIAL) if TRIAL.exists() else dict(plan=_hash(acquisition.PLAN),fit=_hash(acquisition.FIT),rows=[])
    if a['plan']!=_hash(acquisition.PLAN) or a['fit']!=_hash(acquisition.FIT):raise ValueError('Causal evidence changed')
    atlas=acquisition.Atlas(d['rows']); ready=source['ready']
    with np.load(MP.BANK) as f:raw=MP.DeepField(f,'local')
    rank=SEASON.fresh.shot.Coverage(_read(SEASON.fresh.RISK)); release_ids={c['id'] for c in source['cards']}
    with enabled(),MP.centered(ready):
        plant=MP.arena();cam,rig,*lim=MP.resources(plant); actors=[]
        with patch.object(MP,'Fragments',lambda f,e:COURSE.Carried(f,e,practice=[COURSE.PRACTICE],held=release_ids)):
            actors=[Actor(MP.BANK,raw,variant='elastic',budget=28,coverage=rank) for _ in (False,True)]
        try:
            for case in plan['held'][len(a['rows']):limit]:
                i=case['index']; c=source['cards'][i]; old=source['rows'][i]; t=process_time()
                serial,bank=historical_bank(source,i); results=[]
                for use,actor in zip((False,True),actors,strict=True):
                    actor.serial=serial; actor.priors.online.clear(); actor.priors.online.extend(bank)
                    if actor.priors.digest()!=old['memory']['before']:raise ValueError('Historically exact starting bank failed')
                    actor.atlas=atlas;actor.limits=lim;actor.use=use;actor.ordinal=case['leg']
                    r=MP.play(plant,cam,rig,*lim,ready,c,old['shot'],raw,actor,COURSE.OPTIC,'live',2*case['leg']+4)
                    r['causal_action']=actor.acted;r['gap_trace']=actor.public
                    if any(x['draw']!='random' or x['target']!=list(draw(c,j,'random',None)[0]) for j,x in enumerate(r['placements']['requested'])):
                        raise ValueError('Changed prescribed real opponent law')
                    results.append(r)
                stock,active=results
                if stock['actions']!=old['actions'] or digest_json(stock['events'])!=digest_json(old['events']):
                    raise ValueError(f'Cannot call an alternative a repair without exact old stock parity {case["id"]}')
                actually=next((k for k,(x,y) in enumerate(zip(stock['actions'],active['actions'])) if x!=y),None)
                v=case['leg']; x=stock['placements']['delivered'][v];y=active['placements']['delivered'][v]
                matched=all(x[k]==y[k] for k in ('far_contact','near_bounce','target'))
                if not matched:raise ValueError('Shared causal offer changed before actuator intervention')
                if actually is not None:
                    t0=actually*MP.DT
                    if digest_json([e for e in stock['events'] if e['time']<=t0+1.e-8])!=digest_json([e for e in active['events'] if e['time']<=t0+1.e-8]):
                        raise ValueError('Physical prefix was not identical')
                    if x['near_contact'] is not None and x['near_contact']['time']<=t0 or y['near_contact'] is not None and y['near_contact']['time']<=t0:
                        raise ValueError('The alleged correction began after native contact')
                paid=bool(y['near_landed']); touched=bool(y['near_contact']);next_paid=active['placements']['delivered'][v+1:v+2]
                r=dict(case=case,card=c,start_serial=serial,shared=True,first_changed_command=actually,
                        added_touch=bool(touched and not x['near_contact']),paid=paid,
                        real_next_answer=bool(next_paid and next_paid[0]['near_bounce']),stock=stock,active=active,
                        cpu_s=process_time()-t)
                a['rows'].append(r);a['complete']=len(a['rows'])==len(plan['held']);_write(TRIAL,a)
                print('TT162 held',case['id'],actually,bool(x['near_contact']),touched,paid,r['real_next_answer'],round(r['cpu_s'],2),flush=True)
        finally:
            for actor in actors:actor.close()
            if cam.renderer._gl_context is not None:cam.renderer._gl_context.make_current()
            cam.close();plant.close()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--limit',type=int)
    run(p.parse_args().limit)
