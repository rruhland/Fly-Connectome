"""Learn a short stock-body strike from the consequences of real attempts."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from . import tt243_full_table as bench, tt252_registered_motion as prior, tt253_native_bounce as fast
from . import tt37_joint_report as replay
from .tt19_view_full_game import digest_json
from .tt33_joint import flight_at_plane
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer
from .tt72_retarget_trajectory import FullPose

ROOT = Path('artifacts/tt254_consequence_strike')
PLAN = ROOT/'protocol.json'
SOURCE = 12387
HELD = 8599
NEGATIVE = 4563
BUDGET = 8
DT = 1./60.
DEPTHS = (-1.31,-1.43,-1.55)
# A parameter is a z correction (m), pose normal elevation bias, and a signed
# depth preference (m). None includes a demonstrated motion or a hidden state.
SCALES = np.array([.035,.13,.09])


def seal():
    d = _read(prior.NEIGHBORS)
    cards = {c['id']:c for c in d['cards']}
    pins = (prior.NEIGHBORS, prior.ARCHIVE, bench.SOURCE, bench.prior.weights(bench.SOURCE),
            bench.PLAN, bench.prior.course.OPTIC, Path(__file__).resolve().relative_to(Path.cwd()))
    p = dict(assessment=[cards[SOURCE]]*(BUDGET+1)+[cards[NEGATIVE], cards[HELD], cards[HELD]],
             pins={str(x):_hash(x) for x in pins}, practice=Docket_for_json(),
             design='On the fixed full-table origin run an actual stock control, then eight newly issued real approach attempts. Fit no teacher trace, simulate no candidates to grade choices, and read no native ball state. Each inbound high rising RGB track permits one short, rate-limited direct-joint move to an optically forecast intercept and an approximate reflecting face. A low control should remain stock. Learn bounded residual corrections from the actually seen attempted contact gap and just-issued strike outcome flags only. Every game ends naturally or at the unchanged 240 ceiling. Keep both separately sealed held actors frozen and run once only if one practice variant earns both a physical legal return and a legal powered answer. The held measured release and its original independent full-width opponent draw are different, previously archived but untouched by this learner. Recorded native geometry is used only after launch to audit physical comparator equality and action replays.')
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Changed TT254 assignment')
    _write(PLAN,p)


def Docket_for_json():
    return dict(source=SOURCE, held=HELD, negative=NEGATIVE, attempts=BUDGET, depths=list(DEPTHS),
                scales=SCALES.tolist(), high_gate_m=[1.11,1.41], trigger_requires=2,
                receipt='Actual served frame and fresh optical estimates, no pulled-future vision')


def fit(ik, q0, point, normal, low, high, previous=None):
    weight = .095
    def solve(st, sign):
        def err(q, jac=False):
            if jac:
                p,R,J,W=ik.frame(q,True)
                return np.vstack((J, weight*np.cross(W.T,R[:,2]).T, .012*np.eye(5)))
            p,R=ik.frame(q)
            return np.r_[p-point, weight*(R[:,2]-sign*normal), .012*(q-q0)]
        r=least_squares(err,np.clip(st,low+1e-7,high-1e-7),jac=lambda q:err(q,True),
                        bounds=(low,high),max_nfev=21,ftol=2e-4,gtol=1e-5)
        pose,axes=ik.frame(r.x)
        return r.x, float(np.linalg.norm(pose-point)), float(np.linalg.norm(axes[:,2]-sign*normal))
    if previous is not None:
        st,sgn=previous
        return (*solve(st,sgn),sgn)
    candidates=[]
    for seed in (q0, np.array([q0[0], -1.3, -.86, 1.10, q0[4]]), np.array([q0[0], -.8,-.7,.6,q0[4]+.9])):
        for sign in (-1.,1.):
            x,err,ang=solve(seed,sign)
            candidates.append((err+.11*ang+.02*np.max(abs(x-q0)),x,err,ang,sign))
    return min(candidates,key=lambda x:x[0])[1:]


def geometry(f, depth, offset):
    t=(depth+1.29)/f[4]
    v=np.array([f[3],f[4],f[5]-9.81*t])
    p=np.array([f[1]+f[3]*t, depth, f[2]+f[5]*t-4.905*t*t])
    dy=.67-depth
    flight=dy/(3.58*.93)
    vz=(.78-p[2]+4.905*flight**2)/flight
    normal=np.array([-.82*p[0]/flight,3.58,vz])-v
    normal/=np.linalg.norm(normal)
    normal[2]+=offset[1]
    normal/=np.linalg.norm(normal)
    target=p-.026*normal
    target[2]+=offset[0]
    return target,normal,t,p


class Reach(ContinuePlayer):
    """One short geometric joint move, continuously informed by public stereo."""
    def __init__(self,*a,choose,**kw):
        super().__init__(*a,**kw)
        self.choose=choose
        self.kin=FullPose(self.engine.twin)
        self.rate=(self.engine.twin._joint_increments[self.engine.actuators][:5]*
                   DT/self.engine.twin.model.opt.timestep)

    def begin(self):
        super().begin()
        self.param=self.choose()
        self.active=None
        self.pending=None
        self.previous_stamp=None
        self.done=False
        self.trace=[]
        self.closest=None
        self.outer_forecast=None

    def step(self,tick,eye,x,q,reference,base):
        ordinary=super().step(tick,eye,x,q,reference,base)
        if self.param is None or self.done:
            return ordinary
        e=eye.latest
        stamp=None if e is None else round(e.time/DT)
        f=flight_at_plane(e,tick*DT)
        if self.active is None:
            if (f is None or not .24<f[0]<.95 or not .0<f[6]<1.26
                    or not 1.11<f[2]<1.41 or abs(f[1])>.28 or f[5]<.25 or stamp==self.previous_stamp):
                return ordinary
            self.previous_stamp=stamp
            last=self.pending
            self.pending=(stamp,f.copy(),tick)
            if last is None or not 0<stamp-last[0]<=6 or np.max(np.abs(f[1:3]-last[1][1:3]))>.085:
                return ordinary
            opts=[]
            for depth in DEPTHS:
                target,n,t,_=geometry(f,depth,self.param)
                end,err,ang,sgn=fit(self.kin,q[:5],target,n,self.kin.low,self.kin.high)
                eta=f[0]+t
                effort=max(abs(end-reference[:5])/self.rate)/.8
                metric=err+.095*ang+.0010*effort+.020*max(0.,(effort+10)*DT-eta)/DT
                metric+=.48*abs((depth-DEPTHS[1])-self.param[2])
                opts.append((metric,depth,end,err,ang,sgn,eta,effort))
            _,d,end,err,ang,sgn,eta,effort=min(opts,key=lambda x:x[0])
            if err>.080 or ang>.65 or eta<.24:
                return ordinary
            self.active=dict(tick=tick,depth=d,q0=q[:5].copy(),end=end,sign=sgn,
                             eta_tick=tick+eta/DT, last_update=tick, stamp=stamp)
            self.outer_forecast=f.tolist()
        a=self.active
        # Refit only the attained branch. The coarse phase gate was based on pre-impact images.
        if (self.active and tick-a['tick']>=10 and e is not None and e.velocity[1]>1.0) or tick>a['eta_tick']+10:
            self.done=True
            return ordinary
        if (f is not None and -.03<f[0]<.84 and stamp!=a['stamp'] and tick-a['last_update']>=5
                and f[6]<.70 and 1.01<f[2]<1.46):
            target,n,t,_=geometry(f,a['depth'],self.param)
            end,err,ang,sgn=fit(self.kin,a['q0'],target,n,self.kin.low,self.kin.high,(a['end'],a['sign']))
            if err<.095 and ang<.78 and max(abs(end-a['end']))<.48:
                a.update(end=end,eta_tick=tick+(f[0]+t)/DT,last_update=tick,stamp=stamp)
        center,R=self.kin.frame(q[:5])
        p=None
        if e is not None and e.velocity[1]<-.90 and tick*DT-e.time<.072:
            ball,_=e.advance(tick*DT)
            if -1.85<ball[1]<-.96:
                p=ball.tolist()
                delta=ball-center
                n=R[:,2]
                axial=float(delta@n)
                radial=float(np.linalg.norm(delta-axial*n))
                gap=float(np.hypot(max(0.,abs(axial)-.006),max(0.,radial-.076)))-.020
                if self.closest is None or gap<self.closest['gap']:
                    self.closest=dict(tick=tick,gap=gap,world_error=delta.tolist(),axial=axial,radial=radial)
        goal=ordinary.copy()
        goal[:5]=a['end']
        self.trace.append(dict(tick=tick, eta_tick=a['eta_tick'], target=a['depth'], q=q.tolist(),
                               ref=reference.tolist(),goal=goal.tolist(),p=p,center=center.tolist()))
        return goal


def result_flags(row):
    first = next(iter(row['placements']['delivered']),None)
    # Feedback retains outcome bits, not native coordinates, times or shot velocity.
    return dict(touch=bool(first and first['near_contact']), paid=bool(first and first['near_landed']),
                answered=bool(first and first['near_landed'] and len(row['placements']['delivered'])>1))


def rank(r):
    lag=r['strike']['feedback']
    close=r['strike']['closest']
    return (int(lag['answered']),int(lag['paid']),int(lag['touch']),
            -1. if close is None else -close['gap'])


def proposal(trials):
    if not trials:
        return np.zeros(3)
    top=max(trials,key=rank)
    v=np.asarray(top['strike']['param'])
    close=top['strike']['closest']
    used={tuple(r['strike']['param']) for r in trials}
    def choices():
        # On a clean optical miss, first try converting the measured height error
        # into a small command correction. Then try orthogonal finite steps.
        if close and not top['strike']['feedback']['touch']:
            dz=float(np.clip(close['world_error'][2],-.065,.065))
            if abs(dz)>.010:
                yield np.clip(v+[.70*dz,0.,0.],[-.11,-.26,-.18],[.11,.26,.18])
        order=(1,2,0) if top['strike']['feedback']['touch'] else (2,0,1)
        for i in order:
            for sign in (1.,-1.,2.,-2.):
                w=v.copy();w[i]+=sign*SCALES[i]
                yield np.clip(w,[-.11,-.26,-.18],[.11,.26,.18])
    return next(np.asarray(tuple(np.round(c,6))) for c in choices() if tuple(np.round(c,6)) not in used)


def check(row, recorded):
    if row['memory']['before']!=row['memory']['after']:
        raise ValueError('Different stock memory')
    same=digest_json(prior.first_placement(row))==digest_json(prior.first_placement(recorded))
    if not same:
        raise ValueError('The actual original broad arrival changed')
    return same


def run():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):
        raise ValueError('Changed inputs')
    old=_read(prior.NEIGHBORS)
    truth={c['id']:r for c,r in zip(old['cards'],old['rows'],strict=True)}
    deck=p['assessment']
    path=ROOT/'played.json.gz'
    existing=_read(path)['rows'] if path.exists() else []
    rows=list(existing)
    native=bench.prior.mpc.play

    def choose():
        count=len(rows)
        if count in (0,BUDGET+2):
            return None
        trials=rows[1:1+BUDGET]
        if count<=BUDGET:
            return proposal(trials)
        top=max(trials,key=rank)
        return np.asarray(top['strike']['param'])

    def model(*a,**kw):
        return Reach(*a,choose=choose,**kw)

    def instrument(*a,**kw):
        row=native(*a,**kw)
        actor=a[10]
        source=a[7]['id']
        check(row,truth[source])
        row['strike']=dict(param=None if actor.param is None else actor.param.tolist(),
                           feedback=result_flags(row), first_forecast=actor.outer_forecast,
                           closest=actor.closest, controls=actor.trace)
        rows.append(row)
        return row

    def evaluate(n):
        args=argparse.Namespace(n=n, mode='frozen', deck='assessment', cap=bench.CAP,
                                feeds=bench.FEEDS,resume=path.exists())
        with fast.enabled(),patch.object(bench.prior.mpc,'play',instrument):
            bench.evaluate(args,bench.SOURCE,PLAN,path,actor=model)

    # The course reader derives the receipt roster from n, so keep separate
    # blinded transfer and fixed repeated training receipts.
    evaluate(BUDGET+2)


def transfer():
    p=_read(PLAN)
    if any(_hash(Path(k))!=v for k,v in p['pins'].items()):
        raise ValueError('Changed inputs')
    practice=_read(ROOT/'played.json.gz')['rows']
    top=max(practice[1:1+BUDGET],key=rank)
    if not top['strike']['feedback']['answered']:
        print('TT254 no earned source answer; held unchanged',flush=True)
        return
    out=ROOT/'held.json.gz'
    if out.exists():
        return
    transfer_plan=ROOT/'held-protocol.json'
    c=p['assessment'][-1]
    _write(transfer_plan,dict(assessment=[c,c],source=_hash(ROOT/'played.json.gz'),
                                 param=top['strike']['param']))
    rows=[]
    native=bench.prior.mpc.play
    old=_read(prior.NEIGHBORS)
    truth=next(r for q,r in zip(old['cards'],old['rows'],strict=True) if q['id']==HELD)
    def create(*a,**kw):
        return Reach(*a,choose=lambda:np.asarray(top['strike']['param']) if rows else None,**kw)
    def observe(*a,**kw):
        row=native(*a,**kw)
        model=a[10]
        check(row,truth)
        row['strike']=dict(param=None if model.param is None else model.param.tolist(),
                           feedback=result_flags(row),first_forecast=model.outer_forecast,closest=model.closest,controls=model.trace)
        rows.append(row)
        return row
    args=argparse.Namespace(n=2,mode='frozen', deck='assessment',cap=bench.CAP,feeds=bench.FEEDS,resume=False)
    with fast.enabled(),patch.object(bench.prior.mpc,'play',observe):
        bench.evaluate(args,bench.SOURCE,transfer_plan,out,actor=create)


def report():
    p=_read(PLAN)
    s={}
    for name in ('played','held'):
        path=ROOT/(name+'.json.gz')
        if not path.exists():
            continue
        d=_read(path)
        rows=[]
        for c,r in zip(d['cards'],d['rows'],strict=True):
            row=dict(id=c['id'], score=r['score']['learner'], far=r['score']['opponent'],
                     param=r['strike']['param'], controls=len(r['strike']['controls']),
                     closest=r['strike']['closest'], **r['strike']['feedback'])
            rows.append(row)
        s[name]=dict(rows=rows,source=_hash(path))
    _write(ROOT/'results.json',s)
    print(s,flush=True)


def verify():
    won=[]
    for name in ('played','held'):
        path=ROOT/(name+'.json.gz')
        if not path.exists():
            continue
        d=_read(path)
        if name=='played':
            top=max(range(1,1+BUDGET),key=lambda i:rank(d['rows'][i]))
            ix=[0,top,len(d['rows'])-1]
        else:
            ix=[0,1]
        with fast.enabled(),patch.object(replay,'arena',bench.full.arena):
            for i in ix:
                c,r=d['cards'][i],d['rows'][i]
                proof=replay.replay_case(d['ready'],'random',c,r)
                if proof['event_sha256']!=digest_json(r['events']):
                    raise ValueError('Changed action replay')
                won.append(dict(stage=name,index=i,proof=proof))
    _write(ROOT/'native-witnesses.json',dict(proofs=won))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('seal','run','transfer','report','verify'))
    a=p.parse_args()
    globals()[a.stage]()
