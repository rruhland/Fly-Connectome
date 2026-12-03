"""Test autonomous goal choice and the signed-rate pupil on fresh full mixed games."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt416_intent_policy as old, tt416_intent_practice as old_study, tt416_rate_repair as repair
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt420_autonomous_rate')
PLAN=ROOT/'protocol.json'
L,G,MP=old_study.L,old_study.G,old_study.MP
BASE=old_study.ORIGIN
SOURCE=old_study.SOURCE
N=16
SEED=4201203


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
            raise ValueError('Changed enrolled role or acquired direct weights')
        return p
    ref=L.h.old.base.low.pool;raw=ref.measured_launches(G.FEEDS)
    _,_,seeds,deny,bounds,_=ref.reference.candidate_pool()
    manifests=list(G.manifests(before=420));shapes=[]
    for f in manifests:
        for r in G.fresh.records(_read(f)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    q=lambda i:digest_json({k:v for k,v in ref.rotate(raw[i]).items() if k!='id'})
    used={q(i) for i in deny if i in raw}
    for i in sorted(ref.eligible(raw,deny,bounds),key=lambda j:ref.rotate(raw[j])['pos_x']):
        if i%16!=5 or q(i) in used:continue
        shapes.append(i);used.add(q(i))
    if len(shapes)<N:raise ValueError('Reserved residue cannot supply all independent cases')
    rng=np.random.default_rng(SEED)
    ids=[i for g in np.array_split(shapes,4) for i in rng.choice(g,size=N//4,replace=False).tolist()]
    rng.shuffle(ids)
    def seed():
        while (j:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(j);return j
    d=dict(assessment=[dict(ref.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                       for j,i in enumerate(ids)],shots={str(i):ref.rotate(raw[i]) for i in ids},cap=G.CAP)
    files=[Path(__file__).resolve().relative_to(Path.cwd()), old.MODEL,old.FIT,repair.MODEL,repair.FIT,
           old_study.PLAN,BASE,SOURCE,G.weights(SOURCE),L.PLAN,G.FEEDS,G.COURSE.OPTIC,
           Path(repair.__file__),Path(old.__file__)]
    p=dict(schema='tt420-autonomous-achieved-goal-full-transfer',decks={'wide':d},reserved_residue=5,
           pins={str(a):_hash(a) for a in files},raw_pool=len(shapes),roster_seed=SEED,prior_manifests=len(manifests),
           inference='Keep both original TT416 learned artifacts. At the previously used observable inward cue choose an achieved '
             'optical departure goal from the exact TT416 context selector. Run the repaired one-tick actuator-rate field with '
             'short observed history and visibility, initialized in the same public cue convention as its teaching. No teacher, '
             'native outcome, hidden ball/body, trajectory, external goal, or action planning at test. TT412 is the unchanged fallback '
             'and whole-game control. Preserve all physical failures and caps without selection.',
           assessment='16 fixed independent physical releases with stratified raw lateral observations, same independently seeded '
             'actual opponent TT381 in every arm, full natural points. Detect partial safety stops separately. Report typical own '
             'score/length, powered far answers, actual identical-receipt grade updates as well as command and chosen-goal support.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT420 sealed independent physical releases',ids,'pool',len(shapes),flush=True);return p


def valid_cue(x):
    return x is not None and x[4]<-.9 and -1.10<x[1]<old_study.PRE


class Autonomous(repair.Repaired):
    def __init__(self,model,goals):
        self.goals=goals
        super().__init__(model)
        self.policy_hash=digest_json([_hash(repair.MODEL),_hash(old.MODEL),_hash(PLAN),'autonomous'])
    def begin(self):
        super().begin()
        self.gaps=0;self.outgoing=0;self.latched=False;self.trace=[];self._clock=0
    def command(self,x,q,ref,stride,lo,hi):
        self.gaps=0 if x is not None else self.gaps+1
        self.outgoing=self.outgoing+1 if x is not None and x[4]>.9 else 0
        if self.gaps>12 or self.outgoing>=2:
            self.latched=False
        if not self.latched and valid_cue(x):
            self.latched=True
            g=old.goal_choice(self.goals,old.cue(x,q,ref,self.model['home']))
            self.sense.begin() # same causal onset convention used in the acquired teacher windows
            if g is None:self.calls['selector_abstention']+=1
            else:
                self.selected=g;self.receiving=True;self.outward=0;self.calls['chosen_goal']+=1
            self.trace.append(dict(tick=self._clock,goal=None if g is None else (g*old.GOAL_SCALE).tolist(),packet=np.asarray(x).tolist()))
        c=len(self.dist)
        u,k,s=super().command(x,q,ref,stride,lo,hi)
        if self.dist and len(self.dist)>c and k is None:
            # Meter active blind-step CPU without creating a ball observation.
            k=q[:5]
        self._clock+=1
        return u,k,s


@contextmanager
def assigned(p):
    d=p['decks']['wide'];folder=ROOT/'wide-context';folder.mkdir(exist_ok=True,parents=True)
    f=folder/'active-plan.json'
    if not f.exists():_write(f,d)
    elif _read(f)!=d:raise ValueError('Changed independent physical roster')
    with patch.object(L,'ROOT',folder),patch.object(L,'N',N),patch.object(L,'seal',lambda:dict(full_active=d)):
        yield


def run(role):
    p=seal()
    if role=='base':a=old.Probe(None)
    else:
        with np.load(repair.MODEL) as c,np.load(old.MODEL) as g:
            a=Autonomous(dict(c),dict(g))
    path=ROOT/f'{role}.json.gz';bench=old_study.direct_center.center.direct
    if path.exists() and any(r['tt386']['policy_sha256']!=a.policy_hash for r in _read(path)['rows']):
        raise ValueError('Cannot append different direct controller')
    def act(*x,**kw):
        d=bench.play(a)(*x,**kw)
        d['tt420']=dict(protocol_sha256=_hash(PLAN),public_goal_choice=a.trace if role!='base' else [],scope=role)
        return d
    with (assigned(p),patch.object(G,'ContinuePlayer',bench.Checkpoint),patch.object(MP,'play',act),
          patch.object(MP,'DeepField',lambda *a,**kw:None)):
        bench.benchmark.play(SOURCE,path,'mixed')
    done=L.h.finished(path,N)
    if any(r['searches'] or r['planner'] or r['tt386']['candidate_rollouts'] for r in done['rows']):
        raise ValueError('Near model, teacher or physical-fit training escaped into assessment')
    return done


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('phase',choices=('seal','base','autonomous'))
    k=ap.parse_args().phase
    seal() if k=='seal' else run(k)
