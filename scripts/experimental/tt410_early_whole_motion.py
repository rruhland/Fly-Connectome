"""Earlier real coaching followed by an authoritative learned one-step joint target."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt406_wide_handoff as previous
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt410_early_whole_motion')
PLAN=ROOT/'protocol.json'
FIT=ROOT/'fit.json'
MODEL=ROOT/'whole-target.npz'
G,MP,C,L=previous.G,previous.MP,previous.C,previous.L
WIDE=previous.WIDE
SEED=410021226
N={'early':20,'late':6,'wide':12}
LATE_INDEX=(0,3,6,9,12,15)
DEPTH={'early':-.505,'late':previous.DEPTH}
K=32
DT=C.DT


def seal():
    if PLAN.exists():
        d=_read(PLAN)
        archived=ROOT/'acquisition-runner.py.txt'
        sealed_runner=str(Path(__file__).resolve().relative_to(Path.cwd()))
        if any(_hash(archived if z==sealed_runner and archived.exists() else Path(z))!=h for z,h in d['pins'].items()):
            raise ValueError('Sealed physical source or pupil changed')
        return d
    src=L.h.old.base.low.pool;raw=src.measured_launches(G.FEEDS)
    _,_,seeds,ban,bounds,_=src.reference.candidate_pool()
    manifests=list(G.manifests(before=410))
    for f in manifests:
        for v in G.fresh.records(_read(f)):
            i=v.get('id',v.get('release'))
            if isinstance(i,int):ban.add(i)
            seeds.update(v[k] for k in ('seed','reply_seed') if isinstance(v.get(k),int))
    for p in (WIDE,previous.CENTRAL):
        ban.update(r['id'] for r in _read(p)['cards'])
    fingerprints={digest_json({k:v for k,v in src.rotate(raw[i]).items() if k!='id'}) for i in ban if i in raw}
    pool=[]
    for i in sorted(src.eligible(raw,ban,bounds),key=lambda j:src.rotate(raw[j])['pos_x']):
        q=digest_json({k:v for k,v in src.rotate(raw[i]).items() if k!='id'})
        if i%16==3 or q in fingerprints:continue
        fingerprints.add(q);pool.append(i)
    rng=np.random.default_rng(SEED)
    picked={k:[] for k in ('early','wide')}
    for quartile in np.array_split(pool,4):
        q=rng.choice(quartile,8,replace=False).tolist();picked['early']+=q[:5];picked['wide']+=q[5:]
    def seed():
        while (j:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(j);return j
    decks={}
    for k,q in picked.items():
        rng.shuffle(q);decks[k]=dict(assessment=[dict(src.card(i,'full',j,seed()),opening='random',profile='reach',
            reply_seed=seed()) for j,i in enumerate(q)],shots={str(i):src.rotate(raw[i]) for i in q},cap=G.CAP)
    q=decks['early'];late=[q['assessment'][j] for j in LATE_INDEX]
    decks['late']=dict(assessment=late,shots={str(j['id']):q['shots'][str(j['id'])] for j in late},cap=q['cap'])
    pins=[Path(__file__).resolve().relative_to(Path.cwd()),Path(previous.__file__),previous.PLAN,previous.incumbent.PLAN,
          previous.incumbent.MODEL,previous.incumbent.FIT,C.MODEL,C.PLAN,C.FIT,L.PLAN,WIDE,G.weights(WIDE),G.FEEDS,G.COURSE.OPTIC]
    p=dict(schema='tt410-early-paid-authoritative-feedback-v1',decks=decks,pins={str(x):_hash(x) for x in pins},
        random_seed=SEED,eligible_before_draw=len(pool),reserved_residues_mod16=[3],late_control_ordinals=list(LATE_INDEX),
        teaching='20 independent mixed physical points with the frozen TT404 pupil reaching the first newly observed '
          'inward −.505m cue before the real TT352 high-trained planner can actuate. Reuse the exact physical opponent '
          'and window count/timeout as TT406. Six predetermined training starts receive a separate matched full '
          'late −.78m coaching control, same release and far seeds, not fit. Actual same-hit and pre-late commanded '
          'and encoder effects distinguish authority from a nominal earlier clock. No outcome selection.',
        readout='Use real successful, far-answered teacher joint commands from early starts and short causal optical/joint '
          'history. Learn an absolute whole-joint target with a mode of the actually observed coordinated motion. '
          'During supported contexts this can take over the whole incoming action, not a capped late signed residual. '
          'Fresh camera and encoder feedback determine every command. No near model, teacher, case target, '
          'candidate rollout, motor tape, backprop or replay of future actions at deployment.',
        comparison='Fit once after all 26 factual teaching points, then compare original TT404 and new frozen learner '
          'on all 12 distinct, stratified measured broad TT381 complete points. Keep every physical miss and far no-feed. '
          'No held-derived modifications.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    for k,d in decks.items():_write(ROOT/(k+'-plan.json'),d)
    print('TT410 seal', {k:[c['id'] for c in d['assessment']] for k,d in decks.items()},flush=True)
    return p


def history(x,q,ref,q1,x1,home):
    """Raw current optical six-vector and causal short change, actual joint tracking state."""
    return np.r_[x/np.array([.20,.19,.13,1.2,1.25,1.8]),
                 (x-x1)/np.array([.07,.11,.062,1.6,1.5,1.7]),
                 (q[:5]-home[:5])/.51, (ref[:5]-q[:5])/.16, (q[:5]-q1[:5])/.045]


def group_votes(ids,w,modes,old_mode):
    _,n,num=np.unique(ids,return_inverse=True,return_counts=True)
    w=w/np.sqrt(num[n])
    v=np.bincount(modes,weights=w,minlength=3)
    if old_mode is not None:
        v=v.copy();v[old_mode]+=.18*v.mean()
    return w,int(np.argmax(v))


class WholeTarget(previous.incumbent.Corrected):
    def __init__(self):
        super().__init__();self.policy_hash=_hash(MODEL);fit=_read(FIT)
        if self.policy_hash!=fit['model_sha256'] or fit['protocol_sha256']!=_hash(PLAN):
            raise ValueError('Unsealed teacher-free whole-target')
        with np.load(MODEL) as model:
            self.k,self.whole_y,self.mode,self.id,self.radius=(model[k] for k in ('states','targets','mode','ids','support_radius'))
        self.library=cKDTree(self.k)
        self._begin()
    def _begin(self):
        self.q1=None;self.x1=None;self.latent=None
    def begin(self):
        super().begin();self._begin()
    def command(self,x,q,ref,stride,lo,hi):
        ordinary,k,sgn=super().command(x,q,ref,stride,lo,hi)
        key=None
        if x is not None:
            q1=q if self.q1 is None else self.q1
            x1=x if self.x1 is None else self.x1
            key=history(x,q,ref,q1,x1,self.home)
        self.q1=q.copy();self.x1=None if x is None else np.asarray(x).copy()
        if key is None or x[4]>=-.9:
            self.latent=None;self.calls['outside_inbound']+=1;return ordinary,k,sgn
        d,j=self.library.query(key,k=K)
        self.calls['whole_queries']+=1
        if d[0]>=self.radius:
            self.latent=None;self.calls['outside_empirical_authority']+=1;return ordinary,k,sgn
        w=np.exp(-.5*(d/max(d[7],.32))**2)
        w,self.latent=group_votes(self.id[j],w,self.mode[j],self.latent)
        select=self.mode[j]==self.latent
        xq=self.k[j[select]]-key;y=self.whole_y[j[select]]
        w=w[select];w=w/w.sum()
        mean=w@xq; avg=w@y; dx=xq-mean
        beta=np.linalg.solve(dx.T@(w[:,None]*dx)+.13*np.eye(len(key)),dx.T@(w[:,None]*(y-avg)))
        ref_hat=avg-np.clip(mean@beta,-.20,.20)
        # The labels are one exact reference and a short causal feedback aim,
        # not a saved sequence. Every tick chooses from its new camera packet.
        goal=ref.copy();goal[:5]=.72*ref_hat[:5]+.28*ref_hat[5:]
        full=np.clip((np.clip(goal,lo,hi)-ref)/stride,-.8,.8)
        self.calls['whole_joint_authority']+=1
        return full,key,sgn


@contextmanager
def assigned(p,stage):
    d=p['decks'][stage];f=ROOT/(stage+'-context');f.mkdir(exist_ok=True,parents=True)
    q=f/'active-plan.json'
    if not q.exists():_write(q,d)
    elif _read(q)!=d:raise ValueError('Wrong native course')
    with patch.object(L,'ROOT',f),patch.object(L,'N',N[stage]),patch.object(L,'seal',lambda:dict(full_active=d)):
        yield


def play(stage,role):
    p=seal();f=ROOT/f'{stage}-{role}.json.gz'
    with assigned(p,stage):
        if stage!='wide':
            with (patch.object(MP,'play',previous.teacher),patch.object(previous,'DEPTH',DEPTH[stage]),
                  patch.object(previous,'PLAN',PLAN)):
                C.direct.benchmark.play(WIDE,f,'mixed')
        else:
            if not FIT.exists() or not _read(FIT)['advance']:raise ValueError('No actual learned early complete response')
            a=WholeTarget() if role=='taught' else previous.incumbent.Corrected()
            if f.exists() and any(r['tt386']['policy_sha256']!=a.policy_hash for r in _read(f)['rows']):
                raise ValueError('Different frozen actor cannot be appended')
            with (patch.object(MP,'play',C.direct.play(a)),patch.object(MP,'DeepField',lambda *a,**k:None),
                  patch.object(G,'ContinuePlayer',C.direct.Checkpoint)):
                C.direct.benchmark.play(WIDE,f,'mixed')
    arr=L.h.finished(f,N[stage])
    if stage=='wide' and any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in arr['rows']):
        raise ValueError('Unexpected near teacher or alternative simulator action at test')
    return arr


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('role',choices=('seal','fit','early-teach','late-teach','wide-base','wide-taught'))
    arg=ap.parse_args().role
    if arg=='seal':seal()
    elif arg=='fit':
        from .tt410_fit_whole_motion import fit
        fit()
    else:play(*arg.split('-'))
