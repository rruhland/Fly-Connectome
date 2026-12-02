"""Prospective shared face-entry and launch-quality factors on two physical balls."""

import argparse
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt278_fresh_cell_transfer as course, tt288_face_entry_audit as observed
from . import tt280_short_low_audit as low
from .tt29_rally_physics import BladeIK
from .tt4_transfer_trial import _hash, _read, _write
from .tt120_native_continuation import ContinuePlayer

ROOT=observed.ROOT
PLAN=ROOT/'factor-plan.json'
BASE=observed.TT278/'before.json.gz'
PRACTICE=(4944,11500)
HELD=6426
ROLES=((1,0),(0,1),(1,1))
DT=observed.DT
MAX_Q=.30


def taught():
    """Take the paid patch angle, motion and radial offset from own public history."""
    src=next(x for x in _read(observed.REPLAY)['cases'] if x['case']['label']=='0_to_1_after')
    paid=_read(low.ROOT/'donor-9550-lesson.json')
    raw=_read(low.ROOT/'donor-9550-public.json.gz')
    if not src['paid'] or not raw['paid']:
        raise ValueError('The source outcomes did not actually pay')
    first=None
    for a,b in zip(src['public'],src['public'][1:]):
        if a['pv'] is None or b['pv'] is not None:
            continue
        x=np.asarray(a['pv'])
        if x[4]<-1. and x[1]<-1.22:
            first,bound=a,b
            break
    if first is None or not any(r['pv'] is not None and r['pv'][4]>1.4
                                for r in src['public'] if bound['tick']<r['tick']<bound['tick']+21):
        raise ValueError('No observed optical approach, short gap, and onward departure')
    # Evaluate observed body between two reached frames, and look for ball/face
    # continuation of the preceding photo. The private actual contact is not read.
    q0=np.asarray(first['blade']); q1=np.asarray(bound['blade'])
    n0=np.asarray(first['normal']); n1=np.asarray(bound['normal'])
    best=[]
    for i in np.linspace(0.,1.,25):
        p=low.forecast(np.asarray(first['pv']),i*2*DT)
        c=q0+(q1-q0)*i
        n=n0+(n1-n0)*i
        n/=np.linalg.norm(n)
        local=observed.face_proxy(p,c,n)
        best.append((abs(local['front_gap_m']),local,i))
    _,face,blend=min(best,key=lambda r:r[0])
    n=np.asarray(face['normal'])
    e=np.asarray(raw['encoders'])
    t=paid['observed_time_s']
    around=e[(e[:,0]*DT<=t)&(e[:,0]*DT>=t-.056)]
    if len(around)<3:
        raise ValueError('Paid donor has too few attained samples')
    v=((around[-1,7:10]-around[0,7:10])/((around[-1,0]-around[0,0])*DT))
    # 10969 has an optically inferred front amplitude. Store low paid forward
    # speed at both devices without reading the actual native departure states.
    speed=float(np.clip(np.mean([v[1],(q1-q0)[1]/(2*DT)]),.55,1.25))
    return dict(releases=[10969,9550],contact_normal_pitch=float(np.arctan2(n[2],n[1])),
                earned_body_vy_mps=speed,earned_radial_m=float(np.clip(face['radial_m'],.049,.066)),
                observed_crossing_tick=float(first['tick']+2*blend),
                post_photo_tick=bound['tick'])


def cue(x,old,blade,n,ref_center,prior_blade,lesson):
    if (x is None or old is None or not -.1e1*1.31<x[1]<-.78 or not -4.65<x[4]<-2.4 or
            old[4]>-2.10 or x[2]<.82):
        return None
    # A local measured motor lag forecast, clipped to the physically familiar
    # shape of the small arm's current tracking envelope.
    lag=.70*np.clip(ref_center-blade,-.075,.075)
    v=.35*np.clip((blade-prior_blade)/(2*DT),[-.52,-.35,-.52],[.52,.72,.64])
    candidates=[]
    for t in np.linspace(.085,.225,30):
        p=low.forecast(np.asarray(x),t)
        c=blade+lag+v*t
        f=observed.face_proxy(p,c,n)
        candidates.append((abs(f['front_gap_m']),float(t),p,c,f))
    cost,t,p,c,f=min(candidates,key=lambda r:r[0])
    if (cost>.023 or not .86<p[2]<1.026 or abs(p[0])>.30 or f['radial_m']<lesson['earned_radial_m']+.013 or
            f['radial_m']>.189 or np.linalg.norm(low.forecast(np.asarray(old),t+2*DT)-p)>.016):
        return None
    d=p-c
    radial=d-n*(d@n)
    shift = radial*(max(0.,np.linalg.norm(radial)-(.72*lesson['earned_radial_m']))/np.linalg.norm(radial))
    shift=np.clip(shift,[-.105,-.092,-.104],[.105,.092,.104])
    return dict(time=t,ball=p.tolist(),estimated_body=c.tolist(),front_radial_m=f['radial_m'],entry_shift=shift.tolist())


def solve(j,k,pos,angle=None):
    d = np.r_[pos,np.zeros(3) if angle is None else .10*angle]
    mat=np.vstack((j,.10*k))
    return np.clip(np.linalg.solve(mat.T@mat+.024**2*np.eye(5),mat.T@d),-MAX_Q,MAX_Q)


def predicted_outcome(tape):
    """Use public ball continuity/report actual optics outcome without hidden hit clock."""
    seen=tape['optical']
    cut=next((i for i,x in enumerate(seen) if x[0]>=tape['gate']['tick'] and x[2]<-.90 and x[5]<-1.),
             None) if tape['gate'] else None
    if cut is None:
        return None
    for a,b,c in zip(seen[cut:],seen[cut+1:],seen[cut+2:]):
        if min(a[5],b[5],c[5])>1.0 and c[0]-a[0]<=8:
            z=np.array([a,b,c])
            if np.all(np.diff(z[:,2])>.022):
                return dict(tick=int(b[0]),pv=b[1:],seen='advancing_outbound')
    return None


class Coordinated(ContinuePlayer):
    def __init__(self,*a,factors,lesson,**kw):
        super().__init__(*a,**kw)
        self.factors=factors
        self.lesson=lesson
        self.ik=BladeIK(self.engine.twin)
        axes=self.engine.actuators
        env=self.engine.twin
        self.stride=env._joint_increments[axes]*self.engine.predict.micro
        self.lower,self.upper=env._joint_low[axes],env._joint_high[axes]

    def begin(self):
        super().begin()
        self.ph={}
        self.gate=None
        self.entry=None
        self.issued=[]
        self.optical=[]

    def step(self,t,eye,x,q,ref,base):
        stock=super().step(t,eye,x,q,ref,base)
        b,n,j,k=self.ik.pose(q[:5],jacobian=True)
        old=self.ph.get(t-2)
        if not t%2:
            self.ph[t]=(x,b)
            if x is not None:
                self.optical.append([t,*x.tolist()])
        if self.gate is None and old is not None and not t%2:
            z=cue(x,old[0],b,n,self.ik.pose(ref[:5])[0],old[1],self.lesson)
            if z is not None:
                self.gate=dict(tick=t,**z)
                self.entry=solve(j,k,np.asarray(z['entry_shift']))
        if self.gate is None or x is None or x[4]>-.8:
            return stock
        now=(t-self.gate['tick'])*DT
        eta=self.gate['time']
        if now>eta+.041 or x[1]<-1.72:
            return stock
        f1,f2=self.factors
        phase=min(1.,(now+DT)/(.7*eta),max(0.,(eta+.041-now)/.045))
        additive=f1*phase*self.entry
        if f2 and now>=.49*eta:
            # Late local face/velocity adjustment gives no reward merely for a
            # touch. Its targets are from the achieved donor phasing, not aim.
            body_rate=np.clip(0. if old is None else (b[1]-old[1][1])/(2.*DT),-.40,1.40)
            esc=np.clip((self.lesson['earned_body_vy_mps']-body_rate)*.055,-.023,.036)
            pitch=self.lesson['contact_normal_pitch']
            pair=np.sqrt(max(0.,1.-n[0]**2))
            desired=np.r_[n[0],pair*np.cos(pitch),pair*np.sin(pitch)]-n
            armed=min(1.,(now-.49*eta+DT)/max(.029,.20*eta))
            additive+=armed*solve(j,k,np.array([0.,esc,0.]),np.clip(desired,-.35,.35))
        out=stock.copy()
        out[:5]+=np.clip(additive,-MAX_Q,MAX_Q)
        a=np.clip((np.clip(stock,self.lower,self.upper)-ref)/self.stride,-.8,.8)
        z=np.clip((np.clip(out,self.lower,self.upper)-ref)/self.stride,-.8,.8)
        if np.linalg.norm(z-a)>1.e-7:
            self.issued.append(dict(tick=t,baseline=a.tolist(),actually_issued=z.tolist(),blade=b.tolist(),normal=n.tolist()))
        return out


def slate():
    return {i:observed.lookup(BASE,i) for i in (*PRACTICE,HELD)}


def preview():
    d=_read(observed.REPLAY)
    q=taught()
    trials={}
    with closing(observed.rival.arena()) as a:
        ik=BladeIK(a)
        for r in d['cases']:
            label = r['case']['release']
            if label not in (*PRACTICE,HELD):
                continue
            hits=[]
            for i,f in enumerate(r['public'][1:],start=1):
                o=r['public'][i-1]
                ref=ik.pose(np.asarray(f['ref'][:5]))[0]
                s=cue(f['pv'],o['pv'],np.asarray(f['blade']),np.asarray(f['normal']),
                      ref,np.asarray(o['blade']),q)
                if s is not None:
                    hits.append(dict(tick=f['tick'],**s))
            trials[str(label)]=hits
    return trials


def seal():
    baseline=slate()
    pre=preview()
    if not all(pre[str(i)] for i in PRACTICE):
        raise ValueError('No common public phase gate: '+str(pre))
    p=dict(schema='tt288-two-balls-two-realized-factors',practice=[baseline[i][1] for i in PRACTICE],
           held=[baseline[HELD][1]],lesson=taught(),preview=pre,roles=[list(v) for v in ROLES],
           inputs={str(f):_hash(f) for f in (Path(__file__),BASE,course.PLAN,observed.PLAN,observed.REPLAY,
                  low.ROOT/'donor-9550-lesson.json',low.ROOT/'donor-9550-public.json.gz')},
           design='Shared real phase factors learned from the same two paid experiences. Early factor uses the '
                  'actual own moving face and coherent causal optical forecast to preserve attained inboard '
                  'support, while the later factor tracks earned face angle and usable forward movement. '
                  'Both operate on direct five-axis goals with the actual stock clamps. The first two complete '
                  'physical same-arrival points are causal before/entry/quality/joint comparisons. Trials stop '
                  'at native end or first answered near return (cap three). The unmodified exact archived first '
                  'arrival is the zero control. Factor selection uses scored legal outcome, never touch alone. '
                  'Only an actually earned legal and answered rescue with sufficient real motion and no losses '
                  'can justify one held complete native 6426 game. All results including errors and no-contact '
                  'motions remain recorded, no parameter or release sweep. No native future pose or opponent '
                  'sector/release ID enters the factor policies.')
    if PLAN.exists() and _read(PLAN)!=p:
        raise ValueError('Factor study already fixed')
    if not PLAN.exists():
        _write(PLAN,p)
    return p


def play(c, factors, held=False):
    p=_read(PLAN)
    _,_,before=slate()[c['id']]
    name=f'{c["id"]}-{"".join(str(j) for j in factors)}'
    src=ROOT/(name+'-plan.json')
    path=ROOT/(name+'.json.gz')
    doc=dict(assessment=[c],study_sha256=_hash(PLAN),factors=list(factors))
    if src.exists() and _read(src)!=doc:
        raise ValueError('Changed physical role')
    if not src.exists():
        _write(src,doc)
    game=course.active.GAME
    stock=game.prior.mpc.play
    def make(*a,**k):
        return Coordinated(*a,factors=factors,lesson=p['lesson'],**k)
    def playhook(*a,**k):
        r=stock(*a,**k)
        actor=a[10]
        r['tt288']=dict(gate=actor.gate,issued=actor.issued,optical=actor.optical)
        return r
    if not path.exists() or not _read(path)['rows']:
        a=argparse.Namespace(n=1,mode='frozen',deck='assessment',cap=240 if held else 3,
                             feeds=game.FEEDS,resume=path.exists())
        with patch.object(game,'full',observed.rival),patch.object(game.prior.mpc,'play',playhook):
            game.evaluate(a,course.BANKS['before'],src,path,'full',make)
    d=_read(path)
    r=d['rows'][0]
    captured=r['tt288']
    old=before['placements']['delivered'][0]
    o=next((e for e in r['placements']['delivered'] if observed.native_key(e)==observed.native_key(old)),None)
    tape_eval=None
    if o is not None:
        packet=dict(release=c['id'],leg=0,label=name,native_receipt=observed.native_key(old))
        tape_eval=observed.replay(packet,d['ready'],c,r)
        _write(ROOT/(name+'-actual.json.gz'),tape_eval)
    note=dict(role=name,release=c['id'],factors=list(factors),matched=o is not None,
              changed_ticks=len(captured['issued']),cue=captured['gate'],
              touched=bool(o and o['near_contact']),paid=bool(o and o['near_landed']),
              answered=bool(o and o['near_landed'] and len(r['placements']['delivered'])>=2),
              own_far=[r['score']['learner'],r['score']['opponent']],
              face=None if tape_eval is None else tape_eval['front_face_crossing'],
              clearance=None if tape_eval is None else tape_eval['disk_closest']['disk_gap_m'],
              native_contact=None if tape_eval is None else tape_eval['native_contact'],
              separation_not_learned=None if tape_eval is None else tape_eval['departure'],
              optical=predicted_outcome(captured),tape=str(path))
    _write(ROOT/(name+'-receipt.json'),note)
    print(name,note['matched'],note['changed_ticks'],note['touched'],note['paid'],note['answered'],
          note['clearance'],note['face'],note['own_far'],flush=True)
    return note


def run():
    p=seal()
    rows=[]
    for v in ROLES:
        for c in p['practice']:
            q=ROOT/f'{c["id"]}-{"".join(str(j) for j in v)}-receipt.json'
            rows.append(_read(q) if q.exists() else play(c,v))
    eligible=[v for v in ROLES if any(tuple(x['factors'])==v and x['matched'] and x['paid'] and x['answered']
              and x['changed_ticks']>=3 for x in rows)]
    held=None
    if eligible:
        f=max(eligible,key=lambda w:sum(tuple(x['factors'])==w and x['matched'] and x['paid'] and x['answered'] for x in rows))
        held=play(p['held'][0],f,True)
    _write(ROOT/'factor-results.json',dict(plan_sha256=_hash(PLAN),factors=rows,held=held))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('preview','run'))
    if a.parse_args().stage=='preview':
        print(taught(),preview())
    else:
        run()
