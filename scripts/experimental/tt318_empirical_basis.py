"""Outcome-blind local rate basis and matched attained-actuation gate for TT318."""
from contextlib import closing
from pathlib import Path
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import (tt302_original_stereo_replay as optic, tt311_low_practice_opponent as teacher,
               tt312_public_low_overlap as cue, tt314_low_course as previous)
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt318_paired_reward_search')
BASIS=ROOT/'basis.json'
DRY=ROOT/'authority.json'
TD=cue.DT
EPS=.24


def build():
    """Estimate a body response from encoder differences, not any hit quality."""
    if BASIS.exists():
        return _read(BASIS)
    archive=_read(optic.PLAN);d=_read(optic.SOURCES['tt287-live']); sample=[]; provenance={}
    with closing(teacher.native.op.arena()) as arena:
        ctl=arena._arm_ids[1][2];stride=arena._joint_increments[ctl]*arena.control_dt/arena.model.opt.timestep
        lower,upper=arena._joint_low[ctl],arena._joint_high[ctl]
    for v in archive['roster']:
        if v['source']!='tt287-live':continue
        f=optic.ROOT/(optic.key(v)+'.json.gz');p=_read(f);r=d['rows'][v['i']]
        if p['actions_sha256']!=digest_json(r['actions']) or p['exact_original_search_outputs']!=p['original_search_clocks']:
            raise ValueError('Wrong public body fit sample')
        ref=cue.ref_tape(r,d['ready'],stride,lower,upper)[:,:5]
        joints=np.asarray(p['encoder_blade'],float)[:,1:6]; actions=np.asarray(r['actions'],float)[:,:5]
        kept=0
        for t,x,_,ts in p['public_estimate']:
            if t<2 or t+3>=len(joints) or x is None or ts is None or abs(t*TD-ts)>.002 or x[4]>=-1. or not -1.15<x[1]<-.30:
                continue
            q=joints[t];delta=(q-joints[t-2]);l=ref[t]-q; u=actions[t:t+3].mean(axis=0)
            sample.append((np.r_[q,delta,l,u],joints[t+3]-q));kept+=1
        if kept: provenance[str(f)]=dict(hash=_hash(f),samples=kept)
    X,Y=[np.asarray(q) for q in zip(*sample,strict=True)]
    z=X.mean(0);s=np.maximum(X.std(0),.007);A=(X-z)/s;g=Y-Y.mean(0)
    W=np.linalg.solve(A.T@A+1.5*np.eye(A.shape[1]),A.T@g)/s[:,None]
    # Directions in normalized signed issued control coordinates. The score,
    # actual target, and far planner do not occur in this response fit.
    _,sigma,axes=np.linalg.svd(W[-5:].T,full_matrices=False)
    b=axes[:2].T
    for i in range(2):
        b[:,i]*=np.sign(b[np.argmax(np.abs(b[:,i])),i])
    p=dict(scope='Historical outcome-blind least-squares three-tick encoder response to ordinary issued controls. '
                 'Observational body basis, conditional on measured joint q, short dq, and reference lag. Physical '
                 'paired intervention downstream must confirm the modes actually actuate before any scored practice.',
           samples=len(X),releases=len(provenance),source=provenance,source_event_tape=_hash(optic.SOURCES['tt287-live']),
           residual=sum(np.linalg.norm(g-(X-z)@W,axis=1))/len(X),coefficient=W.tolist(),singular_values=sigma.tolist(),
           two_modes=b.tolist(),code=_hash(Path(__file__)))
    ROOT.mkdir(parents=True,exist_ok=True);_write(BASIS,p);return p


def projection(flight,x,b):
    if x is None or not -.99<x[1]<.48 or x[4]>=-1.05:
        return None
    return cue.find_crossing(flight,np.asarray(x),b)


def lawful(h,old):
    return (h is not None and old is not None and cue.LEAD[0]<=h[-1]<=cue.LEAD[1] and
            .245<h[0]<.465 and .880<h[1]<1.055 and np.max(abs((h-np.r_[old[:-1],old[-1]-2*TD])/cue.COH))<=1.)


def mix(original,thermal,elapsed,eta):
    """The exact same bounded time-to-go envelope for both actuator directions."""
    on=max(.35,min(1.,(elapsed+TD)/(.25*eta)))
    off=max(.0,min(1.,(eta+TD-elapsed)/(.23*eta)))
    return np.clip(original+thermal*on*off,-.8,.8)


def find(a,r,c,ready):
    cam,rig,step,lo,hi=optic.stock.resources(a)
    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);eye=optic.stock.Vision(rig,a.control_dt,raw=True)
    eye.eye=optic.stock.LearnedOptics(eye.eye,optic.OPTIC);fc=cue.BallFlight(a)
    last={};qold=None; ref=np.asarray(ready).copy(); clock=SimpleNamespace(body_model=None,previous=None,bounced=False,
                  twin=SimpleNamespace(control_dt=a.control_dt))
    seen=[];base=eye.eye.tracker.detector
    def det(im,prior):
        s=base(im,prior);seen.append(None if s is None else dict(center=s.center.tolist(),clipped=s.clipped));return s
    eye.eye.tracker.detector=det
    with closing(cam):
        for t,u in enumerate(r['actions']):
            seen.clear();q=a.joints.copy();x=optic.stock.observed(eye,t,cam.capture() if t%2==0 else None,q)
            optic.OpticalClinic.observe(clock,t,eye.eye,q,ref.copy());e=eye.eye.latest
            if t%2==0 and e is not None and abs(t*TD-e.time)<.002:
                pt,err=optic.stereo_selected(seen,rig) if len(seen)==2 else (None,None)
                h=projection(fc,x,clock.bounced) if pt is not None and err<=1.8 else None
                if h is not None:
                    last[t]=h
                    if lawful(h,last.get(t-2)):
                        return t,h.tolist(),q.tolist(),ref.tolist()
            a.exchange(u,optic.stock.FAR_COMMAND);ref=np.clip(ref+np.asarray(u)*step,lo,hi)
            if t>=105:break
    return None


def run_authority(p):
    if DRY.exists():return _read(DRY)
    profile=_read(BASIS);transform=np.asarray(profile['two_modes']);d=_read(previous.ROOT/'frozen.json.gz');start=process_time()
    out=[]; far=teacher.native.op
    with patch.object(far,'portfolio',teacher.menu),optic.enabled(),optic.stock.centered(d['ready']),closing(far.arena()) as a:
        ctl=a._arm_ids[1][2];step=a._joint_increments[ctl]*a.control_dt/a.model.opt.timestep
        lo,hi=a._joint_low[ctl],a._joint_high[ctl];blade=a.model.geom('learner_racket').id
        for node in p['initial_cases'][:3]:
            ident=node['card']['id'];c,r=next((c,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==ident)
            data=find(a,r,c,d['ready'])
            if data is None:
                out.append(dict(id=ident,qualifying_cue=None));continue
            t,h,q,reference=data; eta=h[-1];count=int(np.floor(.72*eta/TD))
            if count<6 or t+count>=len(r['actions']):
                out.append(dict(id=ident,qualifying_cue=data,scope_too_short=True));continue
            dots=[]
            for j in range(2):
                for sg in (-1,1):
                    a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed']);ref=np.asarray(reference).copy()
                    for u in r['actions'][:t]:a.exchange(u,optic.stock.FAR_COMMAND)
                    if not np.array_equal(a.joints,np.asarray(q)):
                        raise ValueError('Calibration signed directions did not have the same attained initial encoders')
                    prefix=len(a.events); events=digest_json(a.events); notes=[]
                    for k in range(count):
                        u=np.array(r['actions'][t+k]);u[:5]=mix(u[:5],sg*EPS*transform[:,j],k*TD,eta)
                        a.exchange(u,optic.stock.FAR_COMMAND)
                        notes.append(dict(u=u.tolist(),q=a.joints[:5].tolist(),p=a.data.geom_xpos[blade].tolist(),
                                          n=a.data.geom_xmat[blade].reshape(3,3)[:,2].tolist()))
                        if any(e.get('side')==1 and e['kind']=='contact' for e in a.events[prefix:]):break
                    touched=any(e.get('side')==1 and e['kind']=='contact' for e in a.events[prefix:])
                    dots.append(dict(mode=j,sign=sg,native_prefix=events,hit_censored=touched,actual=notes))
            effects=[]
            for j in range(2):
                u,v=dots[2*j:2*j+2]
                if u['native_prefix']!=v['native_prefix']:
                    raise ValueError('Physical body initial prefix differs by assigned direction')
                def free_trace(x):return x['actual'][:-1] if x['hit_censored'] else x['actual']
                x,y=free_trace(u),free_trace(v);i=min(len(x),len(y))-1
                if i<5:
                    effects.append(dict(mode=j,adequate=False,shared_controls=max(0,i+1)));continue
                x,y=x[i],y[i]; p0=np.linalg.norm(np.asarray(x['p'])-y['p']); angle=float(np.arccos(np.clip(abs(np.asarray(x['n'])@y['n']),0.,1.)))
                edge=p0+.076*angle; change=np.sqrt(np.mean((np.asarray(x['q'])-y['q'])**2))
                effects.append(dict(mode=j,adequate=bool(edge>=.010 and change>=.025),shared_controls=i+1,
                                    native_center_delta_m=float(p0),paddle_equiv_delta_m=float(edge),encoder_rms_rad=float(change)))
            out.append(dict(id=ident,qualifying_cue=data,control_max=count,late_effects=effects,branches=dots))
    counts=[sum(r['late_effects'][i]['adequate'] for r in out if r.get('late_effects')) for i in range(2)]
    receipt=dict(immutable_protocol_sha256=_hash(ROOT/'protocol.json'),basis_sha256=_hash(BASIS),checks=out,
                 actual_body_pass=all(n>=2 for n in counts),measured_start_count=counts,
                 rewards_billed=0,cpu_s=process_time()-start)
    _write(DRY,receipt);print('TT318 authority',counts,receipt['actual_body_pass'],flush=True);return receipt
