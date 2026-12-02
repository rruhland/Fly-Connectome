"""Learn a late, optically measured exit correction on a frozen direct approach."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt395_relative_policy as approach
from .tt19_view_full_game import digest_json
from .tt36_impact import native_ball_pixels
from .tt35_error import triangulate
from .tt4_transfer_trial import _read, _write, _hash

ROOT=Path('artifacts/tt402_exit_learning')
PLAN=ROOT/'protocol.json'
MODEL=ROOT/'learned.npz'
LAW,G,MP=approach.LAW,approach.G,approach.MP
DT=approach.DT
SEED=402021226
STAGES={'practice':('zero','minus','plus'),'held':('zero','fixed','learned')}
FIXED=np.array([.30,.26])
PROBES=np.array([[1.,0.],[0.,1.],[.7071067812,.7071067812],[.7071067812,-.7071067812]])
PATTERN=np.tile(np.arange(4),3)
CONTEXT=np.array([1.0,1.5,1.5,.48,.20,.23,.90,.90])
OUTPUT=np.array([1.1,1.75,1.8])
PRIOR=.24


def smooth(x):
    a=np.clip(x,0.,1.)
    return a*a*(3.-2.*a)


def cue(x,b,old):
    """Continuous gap and closing-state activation solely in the sensed board frame."""
    if x is None:return 0.,None
    normal=b[3:] if b[4]>=0 else -b[3:]
    delta=x[:3]-b[:3]
    depth=float(normal@delta);offset=float(np.linalg.norm(delta-depth*normal))
    vb=(b[:3]-old[:3])/(2*DT)
    closing=float(-normal@(x[3:]-vb))
    age=depth/max(.60,closing)
    g=smooth((.135-age)/.05)*smooth((age+.030)/.045)*smooth((.25-offset)/.10)
    g*=smooth((closing-.55)/.85)*smooth((-x[4]-.45)/.85)
    # Current stereo velocity plus actual observed board orientation and velocity.
    context=np.r_[x[3:],normal[0],normal[2],offset,vb[1],vb[2]]
    return float(g),context


def allocate():
    src=LAW.h.old.base.low.pool;raw=src.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=src.reference.candidate_pool()
    reasons=[]
    for p in G.manifests(before=402):
        for r in G.fresh.records(_read(p)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
        reasons.append(str(p))
    for d in (LAW.seal()['full_active'],*approach.residual.transfer.assign()['decks'].values()):
        deny.update(c['id'] for c in d['assessment'])
        seeds.update(c[k] for c in d['assessment'] for k in ('seed','reply_seed'))
    prior_fingerprints={digest_json({k:v for k,v in src.rotate(raw[i]).items() if k!='id'}) for i in deny if i in raw}
    pool=[];rng=np.random.default_rng(SEED)
    for i in sorted(src.eligible(raw,deny,bounds),key=lambda j:src.rotate(raw[j])['pos_x']):
        shape=digest_json({k:v for k,v in src.rotate(raw[i]).items() if k!='id'})
        if shape not in prior_fingerprints:
            pool.append(i);prior_fingerprints.add(shape)
    roles={k:[] for k in STAGES}
    for quartile in np.array_split(pool,4):
        a=rng.choice(quartile,5,replace=False)
        roles['practice']+=a[:3].tolist();roles['held']+=a[3:].tolist()
    cards={};rng.shuffle(PATTERN.copy())
    patterns=rng.permutation(PATTERN).tolist()
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(s);return s
    for stage,d in roles.items():
        rng.shuffle(d)
        cards[stage]=dict(assessment=[dict(src.card(i,'full',j,seed()),opening='random',profile='reach',
                                          reply_seed=seed()) for j,i in enumerate(d)],
                          shots={str(i):src.rotate(raw[i]) for i in d},cap=G.CAP)
    return dict(decks=cards,probe_index=patterns,pool_size=len(pool),prior_manifest_count=len(reasons))


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=h for x,h in p['pins'].items()):
            raise ValueError('Original sealed late-correction data or actor changed')
        return p
    ROOT.mkdir(exist_ok=True,parents=True);a=allocate()
    files=[Path(__file__).resolve().relative_to(Path.cwd()),Path(__file__).with_name('tt402_exit_fit.py').resolve().relative_to(Path.cwd()),approach.PLAN,approach.POLICY,approach.optical.MAP,LAW.PLAN,G.FEEDS,G.COURSE.OPTIC]
    p=dict(schema='tt402-actual-paired-optic-exit-learning-v1',pins={str(x):_hash(x) for x in files},**a,
           law='Original TT381 mixed law, unchanged, all assignments to natural termination.',
           policy='The TT395 direct actor owns all approach and recovery. A continuous gate depends on current '
                  'optical ball gap/closing state relative to the encoder-calibrated paddle. During that gate '
                  'only, add a small optical-map damped inverse of signed paddle-normal push and face lift. '
                  'Training compares stable zero and equal random-direction sign counterparts of this exact '
                  'mechanism. Every real outcome is retained. Fit departure/success effects on observed paired '
                  'opening perturbations; use successful shorter optical departure histories to define the '
                  'context-dependent desired velocity. No physical contact time, true ball, true paddle, opponent '
                  'receipt ID, target-lane, plan, backprop or queued controls enters the learner.',
           fixed=FIXED.tolist(),dose_probes=PROBES.tolist(),
           advance='At least six practice releases with two issued signed action alternatives on an identical '
                   'actual opening, at least four with both optically witnessed signed departures on those '
                   'identical openings, and a nonzero real legal-return contrast on at least one. Otherwise '
                   'retain full negative practice tapes and do not inspect the eight new assessment launches.',
           evaluation='All eight new assignments in each of zero, generic fixed gains and acquired context gain. '
                      'Minimum for use is net gain in typical whole-point score with no obvious sole outlier, '
                      'and actual restored same-flight touched failures with powered answer rather than contact count.')
    _write(PLAN,p)
    print('TT402 preassigned', {k:[x['id'] for x in z['assessment']] for k,z in a['decks'].items()},flush=True)
    return p


@contextmanager
def assigned(p,stage):
    deck=p['decks'][stage];folder=ROOT/stage;file=folder/'active-plan.json'
    folder.mkdir(exist_ok=True,parents=True)
    if file.exists() and _read(file)!=deck:raise ValueError('Different matched physical course')
    if not file.exists():_write(file,deck)
    with (patch.object(LAW,'seal',lambda:{'full_active':deck}),patch.object(LAW,'ROOT',folder),
          patch.object(LAW,'N',len(deck['assessment']))):
        yield deck


def signed_command(bmap,b,ref,prior,gain,gate,stride,lo,hi):
    axes=approach.tangent(np.array([b[3:]]))
    j=approach.derivative(bmap,np.array([ref]),np.array([prior]),axes,stride,lo,hi)[0]
    factor=1. if b[4]>=0 else -1.
    wanted=np.array([0.,0.,factor*.46*gain[0],0.,factor*.38*gain[1],0.])
    move=np.linalg.solve(j@j.T+.18*np.eye(5),j@wanted)
    return np.clip(prior[:5]+gate*np.clip(move,-.48,.48),-.8,.8)


def readball(frames,rig):
    sightings=[native_ball_pixels(frames[s]) for s in ('left','right')]
    if any(x is None or x.clipped for x in sightings):return None
    pix=[x.center for x in sightings]
    p=triangulate(pix,rig)
    if p is None or not np.isfinite(p).all():return None
    if any(np.linalg.norm(rig.fixed[s].project(p)[:2]-v)>2.25 for s,v in zip(('left','right'),pix)):
        return None
    return p.tolist()


class ExitActor:
    def __init__(self,raw,home,role,stage,probe,learned,receipt):
        self.base=approach.Relative(raw,home);self.mode=role;self.stage=stage
        self.probe=np.asarray(probe);self.model=learned;self.policy_hash=receipt;self.calls=Counter();self.dist=[]
    def begin(self):
        self.base.begin();self.calls.clear();self.dist.clear();self.ticks=[];self.filtered=None
    def command(self,x,q,ref,stride,lo,hi):
        prior,given,sig=self.base.command(x,q,ref,stride,lo,hi)
        b=self.base.b1;old=b if self.base.b2 is None else self.base.b2
        # base shifts its history after computing its output; a separate two-tick history
        # keeps this cue aligned to the newly issued sample.
        if not len(self.ticks):self.history=[b.copy(),b.copy()]
        old=self.history.pop(0);self.history.append(b.copy())
        g,state=cue(x,b,old)
        result=prior.copy();a=np.zeros(2)
        if g>0.:
            if self.filtered is None:self.filtered=state.copy()
            else:self.filtered=.72*self.filtered+.28*state
            if self.stage=='practice':
                a=self.probe*(1 if self.mode=='plus' else -1 if self.mode=='minus' else 0)
            elif self.mode=='fixed':a=FIXED
            elif self.mode=='learned':
                from .tt402_exit_fit import correction
                a=correction(self.model,self.filtered)
            if np.any(a):
                result[:5]=signed_command(self.base.body,b,ref,prior,a,g,stride,lo,hi)
            self.calls['cue']+=1
        else:
            self.filtered=None
        self.calls['commands_changed']+=bool(np.max(abs(result-prior))>1e-8)
        self.calls['controls']+=1
        self.ticks.append([g,None if self.filtered is None else self.filtered.tolist(),a.tolist(),prior.tolist()])
        return result,given,sig


def play(stage,role):
    p=seal();m=None
    if stage=='held':
        if not MODEL.exists():raise ValueError('No advancing learned practice receipt')
        with np.load(MODEL) as a:m=dict(a)
    dest=ROOT/f'{stage}-{role}.json.gz'; receipt=digest_json([_hash(PLAN),stage,role,None if m is None else _hash(MODEL)])
    if dest.exists() and any(r['tt386']['policy_sha256']!=receipt for r in _read(dest)['rows']):
        raise ValueError('Mismatched practice treatment or checkpoint')
    def act(*args,**kw):
        renderer,rig=args[1:3]
        actor=ExitActor(args[9],np.asarray(args[6]),role,stage,PROBES[p['probe_index'][args[7]['index']]],m,receipt)
        rgb=[];original=renderer.capture
        def capture():
            frames=original()
            xyz=readball(frames,rig)
            rgb.append(xyz)
            return frames
        agent=approach.residual.original.play(actor)
        if stage=='practice':
            with patch.object(renderer,'capture',capture):r=agent(*args,**kw)
            if len(rgb)!=(len(r['actions'])+1)//2:raise ValueError('Unaligned stereo exposure stream')
        else:
            r=agent(*args,**kw)
        r['tt402']=dict(ticks=actor.ticks,raw_stereo=rgb,policy=role,stage=stage,
                        active=sum(t[0]>0. for t in actor.ticks),declared_zero=role=='zero')
        if role=='zero' and not np.array_equal(r['actions'],[x[3] for x in actor.ticks]):
            raise ValueError('Zero path must preserve each original command exactly')
        if any(r['searches']) or r['planner'] or r['tt386']['candidate_rollouts']:
            raise ValueError('Unexpected near planning')
        print('TT402',stage,role,args[7]['id'],[r['score'][k] for k in ('learner','opponent')],
              actor.calls['cue'],actor.calls['commands_changed'],flush=True)
        return r
    with (assigned(p,stage),patch.object(G,'ContinuePlayer',approach.residual.original.Checkpoint),
          patch.object(MP,'play',act)):
        approach.BENCHMARK.play(LAW.SOURCE,dest,'mixed')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('seal','practice','held','fit'))
    cli.add_argument('role',nargs='?')
    opts=cli.parse_args()
    if opts.stage=='seal':seal()
    elif opts.stage=='fit':
        from .tt402_exit_fit import fit
        fit()
    else:
        if opts.role not in STAGES[opts.stage]:cli.error('Select a declared treatment')
        play(opts.stage,opts.role)
