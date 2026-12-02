"""Widen the physically corrected central pupil using actually executed broad teacher rescues."""
from argparse import ArgumentParser, Namespace
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from . import tt404_center_handoff as incumbent, tt360_high_vs_ordinary as wide_teacher
from .tt39_turn_time import turn_time
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt406_wide_handoff')
PLAN=ROOT/'protocol.json'
FIT=ROOT/'fit.json'
MODEL=ROOT/'wide-rescue.npz'
C, G, MP=incumbent.center, incumbent.G, incumbent.MP
L=C.mixed
N={'practice':20,'wide':8,'central':8}
SEED=406021226
WIDE=wide_teacher.HIGH
CENTRAL=incumbent.SOURCE
K=24
DEPTH=incumbent.DEPTH
WINDOWS=3


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=d for f,d in p['pins'].items()):raise ValueError('Changed sealed opponent or model')
        return p
    C.seal();incumbent.seal()
    ref=L.h.old.base.low.pool
    original=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    manifests=list(G.manifests(before=406))
    for f in manifests:
        for c in G.fresh.records(_read(f)):
            i=c.get('id',c.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(c[k] for k in ('seed','reply_seed') if isinstance(c.get(k),int))
    for archive in (WIDE,CENTRAL):
        deny.update(c['id'] for c in _read(archive)['cards'])
    shapes={digest_json({k:v for k,v in ref.rotate(original[i]).items() if k!='id'}) for i in deny if i in original}
    q=[]
    for i in sorted(ref.eligible(original,deny,bounds),key=lambda j:ref.rotate(original[j])['pos_x']):
        shape=digest_json({k:v for k,v in ref.rotate(original[i]).items() if k!='id'})
        if shape not in shapes:
            q.append(i);shapes.add(shape)
    rng=np.random.default_rng(SEED);picks={k:[] for k in N}
    for quartile in np.array_split(q,4):
        s=rng.choice(quartile,sum(N.values())//4,replace=False);j=0
        for k,n in N.items():
            picks[k]+=s[j:j+n//4].tolist();j+=n//4
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(s);return s
    decks={}
    for role,ids in picks.items():
        rng.shuffle(ids)
        cards=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
        decks[role]=dict(assessment=cards,shots={str(i):ref.rotate(original[i]) for i in ids},cap=G.CAP)
    pins=[Path(__file__).resolve().relative_to(Path.cwd()), Path(incumbent.__file__),incumbent.PLAN,incumbent.FIT,
          incumbent.MODEL,C.PLAN,C.MODEL,C.FIT,Path(C.__file__),Path(C.core.__file__),L.PLAN,WIDE,CENTRAL,
          G.weights(WIDE),G.weights(CENTRAL),G.FEEDS,G.COURSE.OPTIC]
    p=dict(schema='tt406-paid-reached-state-wide-residual-v1',pins={str(f):_hash(f) for f in pins},decks=decks,
           drawing=dict(seed=SEED,balanced_original_lateral_quartiles=True,available=len(q),prior_manifest_count=len(manifests)),
           pedagogy='TT404 corrected pupil issues every command through the native reached pre-handoff prefix. '
                    'Use real TT352 high/mixed-practiced ordinary planner only during up to three physical training '
                    'takeovers per complete point, same trigger and timeout as TT404. Grade all actual joint moves, '
                    'real success and powered replies on the unchanged stochastic TT381 opponent. Compare matched '
                    'unassisted base points; retain actual geometry variation, later divergence and no-feeds.',
           fit='Learn a signed wide local residual around the full frozen TT404 learner. Only training windows where '
               'the teacher actually changed motion and earned a legal powered-answered return before withdrawing. '
               'Exclude lessons on previously paid identical receipts. Include new divergent later states, with lower '
               'weight. Protect earned historical central keys and the independently unassisted paid practice keys via '
               'a smooth relative-distance guard. No hardcoded region or held result controls the new action.',
           gate='At least 8 actually changed paid and answered corrective windows from at least 4 broad measured '
                'releases, at least 3 previously missed exact inputs; otherwise the new held cohorts stay unopened.',
           enactment='At test, four whole roles including the prior corrected pupil under unchanged central and wide '
                     'law. No near teacher/search, hidden input, motor tape, case ID or queued command. User benefit '
                     'requires meaningful widened score/coverage and central median retention, not one long point.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    for k,d in decks.items():_write(ROOT/(k+'-plan.json'),d)
    print('TT406 sealed', {k:[c['id'] for c in x['assessment']] for k,x in decks.items()},flush=True)
    return p


@contextmanager
def assigned(p,scope):
    d=p['decks'][scope];folder=ROOT/(scope+'-context');folder.mkdir(exist_ok=True,parents=True)
    f=folder/'active-plan.json'
    if f.exists() and _read(f)!=d:raise ValueError('Different exact physical deck')
    if not f.exists():_write(f,d)
    with patch.object(L,'seal',lambda:dict(full_active=d)),patch.object(L,'ROOT',folder),patch.object(L,'N',N[scope]):
        yield


STOCK=MP.play


def teacher(*a,**kw):
    """Run real planner commands, but only after the previous pupil reached its body state."""
    arm,actor,stride,lo,hi=a[0],a[10],*map(np.asarray,a[3:6]);pupil=incumbent.Corrected()
    step=actor.step;engine=actor.engine;exchange=arm.exchange
    sensor=[];attempts=[];window=None;own=0
    def act(t,eye,x,q,ref,raw):
        nonlocal window
        u,key,sign=pupil.command(x,q,ref,stride,lo,hi);goal=np.clip(ref+stride*u,lo,hi)
        if window is not None and (x is not None and (x[4]>.9 or x[1]<-1.78) or t-window['tick']>=27):
            window=None;actor.best=None
        if (window is None and len(attempts)<WINDOWS and x is not None and x[4]<-.9 and -1.10<x[1]<DEPTH
            and (not attempts or attempts[-1]['prior']<own)):
            window=dict(tick=t,prior=own,trigger=x.tolist());attempts.append(window);actor.best=None;actor.next=t
        if window is None:engine.observe(t,eye,q,ref.copy())
        else:goal=step(t,eye,x,q,ref,raw)
        sensor.append(dict(tick=t,phase=sign,key=None if key is None else key.tolist(),u=u.tolist(),
                           owner=None if window is None else window['tick'],
                           x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
        return goal
    def exchange_actual(u,f):
        nonlocal own
        task=exchange(u,f)
        if any(q['kind']=='legal_return' and q['side']==1 for q in task[4]['events']):
            own=MP.audit(arm.events,opening_side=1)['learner']
        return task
    with patch.object(actor,'step',act),patch.object(arm,'exchange',exchange_actual):
        r=STOCK(*a,**kw)
    if len(sensor)!=len(r['actions']) or own!=r['score']['learner']:raise ValueError('Actual control or score clock lost')
    r['tt406']=dict(sensor=sensor,attempts=attempts,pupil_sha256=pupil.policy_hash,protocol_sha256=_hash(PLAN))
    print('TT406 teach',a[7]['id'],len(attempts),r['score']['learner'],r['score']['opponent'],flush=True)
    return r


class Grafted(incumbent.Corrected):
    """Original central actor plus a guarded one-step wide residual."""
    def __init__(self):
        super().__init__(); fit=_read(FIT);self.policy_hash=_hash(MODEL)
        if fit['model_sha256']!=self.policy_hash or fit['plan_sha256']!=_hash(PLAN):
            raise ValueError('Unsealed additional paid sensory-action model')
        with np.load(MODEL) as w:
            self.wx,self.wy,self.wg,self.quality,self.protect=(w[k] for k in ('key','correction','id','weight','protect'))
        self.wider=cKDTree(self.wx);self.guard=cKDTree(self.protect)

    def command(self,x,q,ref,stride,lo,hi):
        u,key,phase=super().command(x,q,ref,stride,lo,hi)
        if phase!=-1:return u,key,phase
        d,j=self.wider.query(key,k=K);neg=float(self.guard.query(key,k=1)[0])
        strength=float(np.exp(-.28*d[0]**2)*np.clip((neg+.12-d[0])/.48,0.,1.))
        self.calls['wide_queries']+=1
        if strength<=1e-6:return u,key,phase
        dx=self.wx[j]-key;w=np.exp(-.5*(d/max(.40,d[6]))**2)*self.quality[j]
        _,m,count=np.unique(self.wg[j],return_inverse=True,return_counts=True);w/=np.sqrt(count[m]);w/=w.sum()
        mean=w@dx;m0=w@self.wy[j];dev=dx-mean
        delta=m0-mean@np.linalg.solve(dev.T@(w[:,None]*dev)+.12*np.eye(len(key)),dev.T@(w[:,None]*(self.wy[j]-m0)))
        v=u.copy();v[:5]+=strength*np.clip(delta,-.50,.50)
        self.calls['wide_correction']+=1
        v=np.clip((np.clip(ref+stride*np.clip(v,-.8,.8),lo,hi)-ref)/stride,-.8,.8)
        return v,key,phase


def assessment_actor(role,scope):
    pupil=Grafted() if role=='grafted' else incumbent.Corrected()
    if scope!='practice':return C.direct.play(pupil),pupil.policy_hash
    def act(*a,**kw):
        keys=[]
        def observe(t,eye,x,q,ref,u,key,sign):
            keys.append([t,None if key is None or sign!=-1 else key.tolist()])
        r=C.direct.play(pupil,observer=observe)(*a,**kw);r['tt406']={'inbound_keys':keys,'protocol_sha256':_hash(PLAN)}
        return r
    return act,pupil.policy_hash


def play(scope,role):
    p=seal();d=p['decks'][scope];plan=ROOT/(scope+'-plan.json');file=ROOT/f'{scope}-{role}.json.gz'
    if scope!='practice' and not _read(FIT)['advance']:raise ValueError('No paid broad learning to transfer')
    live_teacher=role=='teach'
    f,receipt=(teacher,_hash(incumbent.MODEL)) if live_teacher else assessment_actor(role,scope)
    if file.exists():
        rows=_read(file)['rows']
        if live_teacher and any(r['tt406']['protocol_sha256']!=_hash(PLAN) or r['tt406']['pupil_sha256']!=receipt for r in rows):
            raise ValueError('Cannot resume different actual reached state')
        if not live_teacher and any(r['tt386']['policy_sha256']!=receipt for r in rows):
            raise ValueError('Cannot resume different pupil')
    with (patch.object(MP,'play',f),
          patch.object(MP,'DeepField',lambda *a,**kw:None) if not live_teacher else no_patch()):
        if scope!='central':
            with (assigned(p,scope),
                  patch.object(G,'ContinuePlayer',C.direct.Checkpoint) if not live_teacher else no_patch()):
                C.direct.benchmark.play(WIDE,file,'mixed')
        else:
            def measurements(source):
                if Path(source)!=G.FEEDS:raise ValueError('Unexpected measured launch archive')
                return {int(k):v for k,v in d['shots'].items()}
            args=Namespace(n=N[scope],mode='frozen',deck='assessment',cap=d['cap'],feeds=G.FEEDS,resume=file.exists())
            with (C.speed.enabled(),patch.object(C.core,'draw',C.central_draw),patch.object(C.teacher.game,'full',C.core),
                  patch.object(MP,'measured_launches',measurements)):
                C.teacher.game.evaluate(args,CENTRAL,plan,file,'full',C.direct.Checkpoint)
    done=L.h.finished(file,N[scope])
    if not live_teacher and any(r['searches'] or r['tt386']['candidate_rollouts'] for r in done['rows']):
        raise ValueError('Near search contaminated teacher-free held comparison')
    return done


@contextmanager
def no_patch():
    yield


def fit():
    from .tt406_handoff_credit import learn
    return learn()


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('role',choices=('seal','fit','practice-teach','practice-base','wide-base','wide-grafted','central-base','central-grafted'))
    data=ap.parse_args()
    if data.role=='seal':seal()
    elif data.role=='fit':fit()
    else:play(*data.role.split('-'))
