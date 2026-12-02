"""Transport an earned central direct skill in an empirically calibrated body frame."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt408_central_accrual as center, tt413_optical_transport as optical
from . import tt406_wide_handoff as bench
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=optical.ROOT
PLAN=ROOT/'protocol.json'
FIT=ROOT/'fit.json'
MODEL=ROOT/'practice-preference.npz'
STUDENT=center.ROOT/'practice-second-endpoint.npz'
L,G,MP=bench.L,bench.G,bench.MP
SOURCE=bench.WIDE
SEED=413021226
N={'practice':10,'wide':12}
STAGES={'practice':('zero','yaw','face'),'wide':('zero','face','learned')}
BODY_WEIGHT=np.r_[50.,50.,50.,6.,6.,6.]
MAX=.88
BASIS=np.array([.18,1.05,.13,1.2,1.5])
OPTIC_GATE=-.61


def preteach():
    p=[center.ROOT/f'{key}.json.gz' for key in center.BLOCKS];observed=[];poses=[]
    for f in p:
        d=_read(f)
        for r in d['rows']:
            came=[q for q in r['tt408']['sensor'] if q['camera'] is not None and q['camera'][4]<-.9]
            if (a:=next((q for q in came if -1.10<q['camera'][1]<OPTIC_GATE),None)) is not None:
                observed.append(a['camera'][0])
            if r['score']['learner']>0:
                poses += [q['q'] for q in came if -1.46<q['camera'][1]<-1.27]
    home=optical.YawMap().home
    q=np.median(poses,axis=0); q[0]=home[0]
    return p,q,float(np.median(observed)),float(np.clip(np.quantile(abs(np.asarray(observed)-np.median(observed)),.65),.045,.115))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(z))!=s for z,s in p['pins'].items()):raise ValueError('Sealed calibration, course or policy changed')
        return p
    ref=L.h.old.base.low.pool; raw=ref.measured_launches(G.FEEDS); _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    manifests=list(G.manifests(before=413))
    for p in manifests:
        for c in G.fresh.records(_read(p)):
            i=c.get('id',c.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    fingerprints={digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'}) for i in deny if i in raw}
    pool=[]
    for i in sorted(ref.eligible(raw,deny,bounds),key=lambda k:ref.rotate(raw[k])['pos_x']):
        h=digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
        if h in fingerprints or i%16 in (2,3):continue
        fingerprints.add(h);pool.append(i)
    rng=np.random.default_rng(SEED);chosen={k:[] for k in N}
    for ix,q in enumerate(np.array_split(pool,4)):
        n=3 if ix in (0,3) else 2
        g=rng.choice(q,n+3,replace=False).tolist();chosen['practice']+=g[:n];chosen['wide']+=g[n:]
    def sid():
        while (v:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(v);return v
    decks={}
    for k,ids in chosen.items():
        rng.shuffle(ids)
        decks[k]=dict(assessment=[dict(ref.card(i,'full',j,sid()),opening='random',profile='reach',reply_seed=sid())
                                  for j,i in enumerate(ids)],shots={str(i):ref.rotate(raw[i]) for i in ids},cap=G.CAP)
    sources,anchor,median,band=preteach()
    pins=[Path(__file__).resolve().relative_to(Path.cwd()),Path(optical.__file__),optical.MODEL,optical.RECEIPT,
          Path(center.__file__),center.PLAN,STUDENT,bench.incumbent.PLAN,L.PLAN,SOURCE,G.weights(SOURCE),G.FEEDS,G.COURSE.OPTIC,*sources]
    p=dict(schema='tt413-contact-frame-transport-then-reward-fit',pins={str(p):_hash(p) for p in pins},seed=SEED,
           decks=decks,prior_manifests=len(manifests),anchor_encoder=anchor.tolist(),central_camera_x=median,
           old_central_gauge=band,population_size=len(pool),
           action='Use the optically calibrated yaw-induced displacement of a recorded representative central posture '
                  'to translate the current public ball observations and subtract the paired learned joint yaw in body/reference space. '
                  'World stereo velocities and height are not rotated. Recompute the original earned TT408 direct command in that '
                  'coordinate frame. A bounded single damped optical derivative preserves the world-facing blade where selected. '
                  'One actually issued new joint command per clock. No solved table interception target, candidate rollout, '
                  'teacher, saved motor sequence, hidden contact or backprop.',
           learning='Actually play all ten enrolled practice points three times under the same unchanged opponent: original '
                    'TT408, yaw-frame coordinate transfer alone, and coordinate transfer with blade heading preserved. Estimate '
                    'a small reward-conditional preference from exact pre-action public observations and actual legal landings and '
                    'powered answers, then freeze. No reward given for unexecuted geometry.',
           examination='Twelve completely distinct matched reachable TT381 mixed full points in each of the identical original '
                       'skill, fixed world-heading transport and acquired local choice if it earned support. No filtering failures, '
                       'same mixed opponent and fixed body. Promotion requires per-point typical gain and distinct actual powered '
                       'same-ball saves, not just coverage, kinematics or open-loop reflection.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT413 sealed', {k:[c['id'] for c in d['assessment']] for k,d in decks.items()},
          'anchor q',anchor.tolist(),'center band',median,band,flush=True)
    return p


def feature(x):
    return np.asarray(x)[[0,3,2,4,5]]/BASIS


def shifted(x,d):
    b=np.array(x,dtype=float);b[:3]-=d;return b


def transport_pose(yaw,want,step,lo,hi,theta,displacement,correct):
    direct=want.copy();direct[0]+=theta;direct=np.clip(direct,lo,hi)
    if not correct:return direct
    mapped=yaw.predict(want)[0];mapped[:3]+=displacement
    point=yaw.predict(direct)[0];h=np.zeros((5,6));h[:,:5]=np.eye(5)*.009
    jac=(yaw.predict(direct+h)-yaw.predict(direct-h)).T/.018
    j=jac*BODY_WEIGHT[:,None];dy=(mapped-point)*BODY_WEIGHT
    e=np.linalg.solve(j.T@j+.55*np.eye(5),j.T@dy)
    direct[:5]+=np.clip(e,-.22,.22)
    return np.clip(direct,lo,hi)


def decision(m,when):
    x,p,delta=m['x'],m['reward'],m['doses']
    d=np.sqrt(np.mean((x-when)**2,axis=1))
    w=np.exp(-.5*(d/.65)**2);minimum=float(d.min())
    if minimum>1.35:return 'zero'
    values=(w@p)/(w.sum()+.80) - np.r_[0.,.065,.065]
    # A supported positive difference, not an equality, authorizes a general transform.
    return ('zero','yaw','face')[int(np.argmax(values))]


class Transported:
    def __init__(self,p,mode,m,receipt):
        self.original=center.Carried(STUDENT);self.canonical=center.Carried(STUDENT)
        self.yaw=optical.YawMap();self.anchor=np.array(p['anchor_encoder']);self.base_pose=self.yaw.predict(self.anchor)[0]
        self.x0=p['central_camera_x'];self.band=p['old_central_gauge'];self.mode=mode;self.model=m
        self.policy_hash=receipt;self.calls=Counter();self.dist=[]
        qp=self.anchor.copy();qm=self.anchor.copy();qp[0]+=.07;qm[0]-=.07
        self.dx=(self.yaw.predict(qp)[0,0]-self.yaw.predict(qm)[0,0])/.14
        if abs(self.dx)<.11:raise ValueError('No measured shoulder transport authority')
        self.begin()

    def begin(self):
        self.original.begin();self.canonical.begin();self.calls.clear();self.dist.clear()
        self.theta=0.;self.selected=None;self.gain=0.;self.cues=[];self.gap=0;self.clock=0
        self.metrics=[]

    def command(self,x,q,ref,stride,lo,hi):
        u,key,sig=self.original.command(x,q,ref,stride,lo,hi);chosen=None
        if x is None:self.gap+=1
        else:self.gap=0
        if (x is not None and x[4]>.9 and x[1]>.30) or self.gap>13:
            self.selected=None;self.gain=0.
        if self.selected is None and x is not None and x[4]<-.9 and -1.10<x[1]<OPTIC_GATE:
            seen=x[0]-self.x0; role=self.mode if self.mode!='learned' else decision(self.model,feature(x))
            chosen=role;self.selected=role
            target=np.sign(seen)*max(abs(seen)-.61*self.band,0.)
            self.gain=float(np.clip(1.44*target/self.dx,-MAX,MAX)) if role!='zero' and abs(seen)>.60*self.band else 0.
            self.cues.append(dict(tick=self.clock,packet=x.tolist(),choice=role,theta=self.gain))
            self.calls['chosen_'+role]+=1
        self.theta+=float(np.clip(self.gain-self.theta,-.068,.068))
        raw_input=x;u0=u.copy();actual=False
        if abs(self.theta)>1e-7:
            qa=self.anchor.copy();qa[0]+=self.theta
            displacement=self.yaw.predict(qa)[0,:3]-self.base_pose[:3]
            qc=q.copy();rc=ref.copy();qc[0]-=self.theta;rc[0]-=self.theta
            raw_input=None if x is None else shifted(x,displacement)
            uc,key,sig=self.canonical.command(raw_input,qc,rc,stride,lo,hi)
            desired=np.clip(rc+stride*uc,lo,hi)
            want=transport_pose(self.yaw,desired,stride,lo,hi,self.theta,displacement,self.selected=='face')
            u=np.clip((want-ref)/stride,-.8,.8);actual=True
            self.calls['transport_active']+=1
        else:
            self.canonical.command(raw_input,q,ref,stride,lo,hi)
            self.calls['old_direct']+=1
        self.metrics.append([self.clock,float(self.theta),float(np.max(abs(u-u0))),actual,chosen])
        self.clock+=1
        return u,key,sig


@contextmanager
def assigned(p,stage):
    d=p['decks'][stage];f=ROOT/(stage+'-context');f.mkdir(exist_ok=True,parents=True)
    q=f/'active-plan.json'
    if not q.exists():_write(q,d)
    elif _read(q)!=d:raise ValueError('Wrong independently assigned deck')
    with patch.object(L,'ROOT',f),patch.object(L,'N',N[stage]),patch.object(L,'seal',lambda:dict(full_active=d)):
        yield


def play(stage,role):
    p=seal();m=None
    if stage=='wide':
        f=_read(FIT)
        if not f['advance']:raise ValueError('No physically earned evidence for another mode')
        if _hash(MODEL)!=f['model_sha256']:raise ValueError('Unsealed preference')
        with np.load(MODEL) as z:m=dict(z)
    mark=digest_json([_hash(PLAN),role,None if m is None else _hash(MODEL)])
    pupil=Transported(p,role,m,mark);path=ROOT/f'{stage}-{role}.json.gz'
    if path.exists() and any(r['tt386']['policy_sha256']!=mark for r in _read(path)['rows']):
        raise ValueError('Different frozen transport appended at point boundary')
    def act(*a,**kw):
        r=center.center.direct.play(pupil)(*a,**kw)
        if role=='zero' and any(v[1]!=0. or v[2]!=0. for v in pupil.metrics):raise ValueError('Zero role affected the wire')
        r['tt413']=dict(policy=role,cues=pupil.cues,metrics=pupil.metrics)
        return r
    with (assigned(p,stage),patch.object(MP,'play',act),patch.object(G,'ContinuePlayer',center.center.direct.Checkpoint),
          patch.object(MP,'DeepField',lambda *a,**k:None)):
        center.center.direct.benchmark.play(SOURCE,path,'mixed')
    o=L.h.finished(path,N[stage])
    if any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in o['rows']):
        raise ValueError('Teacher appeared at evaluation')
    return o


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('action',choices=('seal','fit','practice-zero','practice-yaw','practice-face','wide-zero','wide-face','wide-learned'))
    k=ap.parse_args().action
    if k=='seal':seal()
    elif k=='fit':
        from .tt413_fit_transport import fit
        fit()
    else:play(*k.split('-'))
