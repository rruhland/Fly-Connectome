"""Test one public, reward-gated contact-height change against a polarity control."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt264_reactive_games as game, tt275_wing_exposure as banks
from . import tt280_short_low_audit as cases, tt280_low_correction as learner
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt38_joint_mpc import LEASE
from .tt120_native_continuation import ContinuePlayer

ROOT = cases.ROOT
PLAN = ROOT / 'pulse-protocol.json'
RESULTS = ROOT / 'pulse-results.json'
DONOR = ROOT / 'donor-9550-lesson.json'
PRACTICED, CONTROL, HELD = 14411, 2721, 15345
DT = cases.DT
WINDOW = 9
RATE_MASS = .235


def body_features(blade, prev_blade, ref, prev_ref, seconds):
    return np.array([ref-blade, (blade-prev_blade)*seconds/(2.*DT),
                     (ref-prev_ref)*seconds/(2.*DT)]).T


def body_prior():
    """Public-only achieved lag model, fitted on releases outside the test docket."""
    scans=_read(ROOT/'before-low.json.gz')
    data=[[],[],[]]
    for row in scans['rows']:
        if row['card']['id'] in (PRACTICED,CONTROL,HELD):
            continue
        for a in row['arrivals']:
            t=a['public']
            for i in range(2,len(t)-9):
                x=t[i]['optical']
                if x is None or not -1.38<x[1]<-.88 or x[4]>-1.2:
                    continue
                b,old,r,oldr=[np.asarray(y) for y in (t[i]['blade'],t[i-2]['blade'],
                                                     t[i]['reference_blade'],t[i-2]['reference_blade'])]
                for n in (4,6,8,9):
                    future=np.asarray(t[i+n]['blade'])
                    features=body_features(b,old,r,oldr,n*DT)
                    for j in range(3):
                        data[j].append((features[j],future[j]-b[j]))
    coeff=[]
    for items in data:
        if len(items)<25:
            raise ValueError('Too little physically observed stock tracking to estimate lead')
        xs=np.asarray([v for v,_ in items])
        ys=np.asarray([y for _,y in items])
        coeff.append(np.linalg.solve(xs.T@xs+.004*np.eye(3),xs.T@ys).tolist())
    return np.asarray(coeff)


def support(x, q, blade, normal, features, learned, motion, earlier):
    """Estimate stock's future relative ball/paddle position, with no fixed hitting plane."""
    if x is None or not -1.41<x[1]<-1.075 or not -4.45<x[4]<-2.55:
        return None
    # Forward-compatible and modest enough for a local positional action.
    if not .890<x[2]<1.06 or not -.55<x[5]<.90 or normal[1]<.57:
        return None
    if earlier is None or earlier[4] > -1.25:
        return None
    sampled=[]
    for time in np.linspace(.046,.153,22):
        p=cases.forecast(np.asarray(x),time)
        dxyz=np.sum(motion*body_features(blade,*features,time),axis=1)
        center=blade+np.clip(dxyz,-.105,.105)
        d=p-center
        sampled.append((abs(d@normal-.012),time,d,center,p))
    err,time,d,center,p=min(sampled,key=lambda r:r[0])
    if (err > .032 or not .035<abs(p[0])<.277 or abs(d[0])>.095
            or np.linalg.norm(cases.forecast(np.asarray(earlier),time+2.*DT)-p)>.018):
        return None
    current = float(d[2])
    displacement=float(np.clip(current-learned,-.050,.050))
    if not -.082<current-learned<-.011:
        return None
    return dict(eta_s=float(time), ball=p.tolist(), blade=center.tolist(), relative=d.tolist(),
                desired_height_delta=displacement, q=q[:5].tolist())


def joint_direction(jac, angle, delta, stride):
    mat=np.vstack((jac,.079*angle))
    goal=np.array([0.,0.,delta,0.,0.,0.])
    dq=np.linalg.solve(mat.T@mat+.018**2*np.eye(5),mat.T@goal)
    rates=dq/(4.5*stride[:5])
    rate=max(1.,np.linalg.norm(rates)/RATE_MASS)
    return rates/rate


def pulse(orig, vec, polarity, age):
    gain=min(1.,(age+1)/2.,(WINDOW-age)/3.)
    base=orig.copy()
    # Preserve symmetric rate room in both signs, rather than letting the
    # stock hardware cap eat the reversed pulse on an already saturated rail.
    room=np.maximum(0.,.8-np.abs(orig[:5]))
    applied=np.clip(gain*vec,-room,room)
    base[:5]+=polarity*applied
    return base


def library():
    _,_,runs=cases.qualified(cases.ROLLS['before'])
    return {c['id']:(c,r) for c,r,_ in runs}


def preflight():
    proof=_read(ROOT/'before-low.json.gz')
    learned=_read(DONOR)['learned_dz_m']
    motion=body_prior()
    candidates={}
    for row in proof['rows']:
        if row['card']['id'] not in (PRACTICED, CONTROL, HELD):
            continue
        entries=[]
        for v in row['arrivals']:
            h=v['public']
            last=-99
            ok=[]
            for i,f in enumerate(h[2:],start=2):
                starts=[n for n in v['searches_through_end'] if n['tick']==f['tick'] and n.get('chosen') and n.get('robust',0)>=1]
                if starts:
                    last=f['tick']
                if f['tick']-last<LEASE:
                    continue
                if f['tick']%2:
                    continue
                rec=support(np.asarray(f['optical']) if f['optical'] is not None else None,np.asarray(f['q']),
                            np.asarray(f['blade']),np.asarray(f['face']),
                            tuple(np.asarray(k) for k in (h[i-2]['blade'],f['reference_blade'],h[i-2]['reference_blade'])),
                            learned,motion,h[i-2]['optical'])
                if rec:
                    ok.append(dict(tick=f['tick'],**rec))
            entries.append(dict(leg=v['leg'],matched_public_windows=ok,paid=v['paid']))
        candidates[str(row['card']['id'])]=entries
    return candidates


def seal():
    inputs=(Path(__file__),Path(learner.__file__),DONOR,ROOT/'before-low.json.gz',cases.PLAN,
            cases.ROLLS['before'],banks.SOURCE,game.core.stock.weights(banks.SOURCE))
    lib=library()
    overlap=preflight()
    if not overlap[str(PRACTICED)][0]['matched_public_windows']:
        raise ValueError(f'No supported stock cue on the chosen actual miss: {overlap}')
    out=dict(schema='tt280-public-low-offset-polarity',input_sha256={str(p):_hash(p) for p in inputs},
             assessment=[lib[x][0] for x in (PRACTICED,CONTROL,HELD)], learned_dz_m=_read(DONOR)['learned_dz_m'],
             actuator_forecast=body_prior().tolist(),
             worked_leg={str(PRACTICED):0,str(CONTROL):0,str(HELD):13},preflight=overlap,
             design='Compare one additive learned signed rate pulse to opposite polarity at the same '
                    'causal observed moving face window. Ordinary five-axis rates and bounds, no extra '
                    'pass over phase or amplitudes. The learned quantity is the own ball-to-blade vertical '
                    'offset at the visible innovation in one actually paid separate release. The current '
                    'public optical track and a short achieved encoder-lag regression predict the stock '
                    'interception offset. A robust existing plan suppresses new actions. Native timing, '
                    'sector and exact gap are evaluation-only. The sole selected practice miss is 14411/0 '
                    'because its physical recorded miss is small; no new release sampling is allowed. A '
                    'control run on an already paid 2721 is unconditional. Held 15345 is examined once, '
                    'only if the same physical ball pays in positive and remains unpaid in the sign control.')
    if PLAN.exists() and _read(PLAN)!=out:
        raise ValueError('Changed bounded active assignment')
    if not PLAN.exists():
        _write(PLAN,out)
    return out


class ShortOffset(ContinuePlayer):
    def __init__(self,*a,learned,polarity,motion,**kw):
        super().__init__(*a,**kw)
        self.learned,self.polarity=float(learned),float(polarity)
        self.motion=np.asarray(motion)
        t=self.engine.twin
        ax=self.engine.actuators
        self.stride=t._joint_increments[ax]*self.engine.predict.micro
        self.lo,self.hi=t._joint_low[ax],t._joint_high[ax]
        self.body=BladeIK(t)

    def begin(self):
        super().begin()
        self.ref_trail=[]
        self.body_trail=[]
        self.optical_trail=[]
        self.issued=[]
        self.entries=[]
        self.private_start=None  # Internal lease index, not a simulator state.
        self.vector=None
        self.last_robust=-100
        self.last_open=-100

    def search(self,t,x,q,ref,base):
        prior_len=len(self.notes)
        super().search(t,x,q,ref,base)
        if len(self.notes)>prior_len and self.notes[-1].get('chosen') and self.notes[-1].get('robust',0)>=1:
            self.last_robust=t

    def step(self,t,eye,x,q,ref,base):
        orig=super().step(t,eye,x,q,ref,base)
        ref_body=self.body.pose(ref[:5])[0]
        blade,normal=self.body.pose(q[:5])
        self.ref_trail=(self.ref_trail+[ref_body])[-3:]
        self.body_trail=(self.body_trail+[blade])[-3:]
        self.optical_trail=(self.optical_trail+[x])[-3:]
        if t-self.last_robust<LEASE or x is None or x[4]>=-.90:
            self.private_start=None
            return orig
        if self.private_start is not None:
            age=t-self.private_start
            if 0<=age<WINDOW:
                return self.issue(orig,t,ref,age)
            self.private_start=None
        if len(self.ref_trail)<3 or t%2 or t-self.last_open<34 or not self.engine.bounced:
            return orig
        cue=support(x,q,blade,normal,(self.body_trail[0],ref_body,self.ref_trail[0]),
                    self.learned,self.motion,self.optical_trail[0])
        if cue is None:
            return orig
        _,_,jac,angle=self.body.pose(q[:5],jacobian=True)
        self.private_start=self.last_open=t
        self.vector=joint_direction(jac,angle,cue['desired_height_delta'],self.stride)
        self.entries.append(dict(tick=t,polarity=self.polarity,vector=self.vector.tolist(),**cue))
        return self.issue(orig,t,ref,0)

    def issue(self,goal,tick,ref,age):
        local=np.clip((np.clip(goal,self.lo,self.hi)-ref)/self.stride,-.8,.8)
        new=pulse(local,self.vector,self.polarity,age)
        checked=np.clip((np.clip(ref+new*self.stride,self.lo,self.hi)-ref)/self.stride,-.8,.8)
        edited=np.linalg.norm(checked-local)
        if edited<1e-7:
            return goal
        self.issued.append(dict(tick=tick,stock=local.tolist(),actual=checked.tolist(),norm=float(edited)))
        return ref+checked*self.stride


def play(label, c, polarity, lesson, leg):
    actual=library()[c['id']][1]
    sub=ROOT/(label+'-plan.json')
    out=ROOT/(label+'.json.gz')
    protocol=dict(assessment=[c],scope=_hash(PLAN),polarity=polarity)
    if sub.exists() and _read(sub)!=protocol:
        raise ValueError('Changed role')
    if not sub.exists():
        _write(sub,protocol)
    runner=game.core.game
    inner=runner.prior.mpc.play
    def instrument(*a,**kw):
        r=inner(*a,**kw)
        r['tt280']=dict(entries=a[10].entries,rates=a[10].issued)
        return r
    def build(*a,**kw):
        return ShortOffset(*a,learned=lesson,polarity=polarity,motion=_read(PLAN)['actuator_forecast'],**kw)
    if not out.exists() or not _read(out)['rows']:
        cfg=argparse.Namespace(n=1,mode='frozen',deck='assessment',cap=240,feeds=runner.FEEDS,resume=out.exists())
        with patch.object(runner,'full',game.opponent),patch.object(runner.prior.mpc,'play',instrument):
            runner.evaluate(cfg,banks.SOURCE,sub,out,'full',build)
    checked=_read(out)['rows'][0]
    expected=actual['placements']['delivered'][leg]
    sig=lambda o:digest_json([o['far_contact'],o['near_bounce'],o['receive_line']])
    current=next((o for o in checked['placements']['delivered'] if sig(expected)==sig(o)),None)
    entries=checked['tt280']['entries']
    settled=(current or {}).get('near_contact')
    native_sep=settled and next((e for e in checked['events'] if e.get('collider')=='learner_racket' and e['time']>=settled['time']),None)
    t0=expected['far_contact']['time']
    t1=(settled or checked['events'][-1])['time']
    rates=[r for r in checked['tt280']['rates'] if t0<r['tick']*DT<t1]
    rec=dict(label=label,release=c['id'],leg=leg,matched=current is not None,earlier_paid=leg,
             matched_stock_paid=expected['near_landed'],paid=bool(current and current['near_landed']),
             answered=bool(current and current['near_landed'] and len(checked['placements']['delivered'])>leg+1),
             touched=bool(settled),native_outbound=None if native_sep is None else native_sep['velocity'],
             first_change=next((i for i,(u,v) in enumerate(zip(actual['actions'],checked['actions'])) if u!=v),None),
             score=[checked['score']['learner'],checked['score']['opponent']],
             actual_changed_ticks=len(rates),actual_delta_l2=sum(r['norm']**2 for r in rates)**.5,
             saved=str(out),entries=entries)
    print(label,rec,flush=True)
    return rec


def run():
    p=seal()
    a,b,c=p['assessment']
    lesson=p['learned_dz_m']
    learned=play('learned',a,1.,lesson,0)
    reverse=play('reverse',a,-1.,lesson,0)
    protect=play('paid-control',b,1.,lesson,0)
    held=None
    if learned['matched'] and learned['paid'] and learned['actual_changed_ticks']>=3 and reverse['matched'] and not reverse['paid']:
        held=play('held',c,1.,lesson,13)
    _write(RESULTS,dict(scope=_hash(PLAN),learned=learned,negative=reverse,protected=protect,held=held))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('preview','seal','run'))
    stage=p.parse_args().stage
    if stage=='preview':
        print(preflight())
    else:
        (seal if stage=='seal' else run)()
