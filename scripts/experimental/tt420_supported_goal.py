"""A single alternative: choose an earned optical goal only on causal actuator support."""
from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt420_autonomous_rate as base, tt416_rate_repair as repair, tt416_intent_policy as old
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=base.ROOT/'support-first'
PLAN=ROOT/'protocol.json'
N=12
SEED=4202203
MODES=('base','autonomous','support-first')
L,G,MP=base.L,base.G,base.MP


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(x))!=h for x,h in p['pins'].items()):raise ValueError('Changed causal readout or evaluated sources')
        return p
    prior=base.seal()
    if not (base.ROOT/'results.json').exists():raise ValueError('Clarify actual initial support before enrolling alternate')
    pool=L.h.old.base.low.pool;raw=pool.measured_launches(G.FEEDS);_,_,seeds,deny,bounds,_=pool.reference.candidate_pool()
    for path in G.manifests(before=421):
        for r in G.fresh.records(_read(path)):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    deny.update(x['id'] for x in prior['decks']['wide']['assessment'])
    def f(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    shapes={f(i) for i in deny if i in raw};choices=[]
    for i in sorted(pool.eligible(raw,deny,bounds),key=lambda j:pool.rotate(raw[j])['pos_x']):
        if i%16==5 and f(i) not in shapes:
            choices.append(i);shapes.add(f(i))
    rng=np.random.default_rng(SEED)
    ids=[v for q in np.array_split(choices,4) for v in rng.choice(q,3,replace=False).tolist()]
    rng.shuffle(ids)
    def seed():
        while (s:=int(rng.integers(1,2**30))) in seeds:continue
        seeds.add(s);return s
    d=dict(assessment=[dict(pool.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                       for j,i in enumerate(ids)],shots={str(i):pool.rotate(raw[i]) for i in ids},cap=G.CAP)
    specs=[Path(__file__).resolve().relative_to(Path.cwd()),Path(base.__file__),base.PLAN,repair.MODEL,old.MODEL,base.BASE,
           base.ROOT/'results.json',L.PLAN,base.SOURCE,G.weights(base.SOURCE)]
    p=dict(schema='tt420-support-first-prospective-alternative',decks={'wide':d},pins={str(f):_hash(f) for f in specs},
        motive='The first autonomous goal often had no physical issued-rate neighborhood. Test matching the current optical state, '
               'physical encoder and already-issued public command history to the goal+rated-action examples together. Can wait '
               'during the actual visible inward approach while TT412 still acts. Once selected, the same existing rate interpolant '
               'and limits produce one direct fresh output. Goals come from actual paid optical descriptions, no forward sim or '
               'saved action sequence. Do not change the trained numerical kernels or weigh actual held outcomes.',
        comparison='All 12 genuinely separate ordinary mixed points per arm, same baseline, exact original autonomous, one new '
                   'support-first causally informed direct option. Same physically enacted TT381 law and no score or opponent metadata '
                   'in the acting policy. Count available alternatives, fallback, physical branch changes and actual typical returns.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);print('TT420 support-first sealed extra fresh IDs',ids,flush=True);return p


def supported(goal_model, tree, now, state):
    close=np.linalg.norm(goal_model['winning_x']-now,axis=1)
    group=np.flatnonzero(close<=2.8)
    if not len(group):return None,None
    candidates=goal_model['winning_g'][group]
    keys=np.broadcast_to(state,(len(group),len(state))).copy()
    keys[:,27:31]=candidates
    distance,_=tree.query(keys,k=1)
    good=np.flatnonzero(distance<1.85)
    if not len(good):return None,float(distance.min())
    # Only one actually archive-supported optical goal is chosen. This never
    # evaluates, generates or simulates the future motor choices for a goal.
    j=good[np.argmin(distance[good]+.22*close[group][good])]
    return candidates[j].copy(),float(distance[j])


class SupportFirst(base.Autonomous):
    def __init__(self,model,goals):
        super().__init__(model,goals)
        self.policy_hash=digest_json([_hash(repair.MODEL),_hash(old.MODEL),_hash(PLAN),'support-first'])
    def begin(self):
        super().begin();self.pending=False
    def command(self,x,q,ref,stride,lo,hi):
        incumbent,key,s=self.base.command(x,q,ref,stride,lo,hi);output=incumbent
        self.gaps=0 if x is not None else self.gaps+1
        self.outgoing=self.outgoing+1 if x is not None and x[4]>.9 else 0
        if self.gaps>12 or self.outgoing>=2:
            self.selected=None;self.pending=False;self.latched=False
        if not self.latched and base.valid_cue(x):
            self.pending=True;self.latched=True
            self.sense.begin()  # preserve the original active-cue observation convention
        if self.selected is not None or self.pending:
            g=np.zeros(4) if self.selected is None else self.selected
            state=self.sense.key(x,q,ref,g)
            if self.selected is None and x is not None and x[4]<-.9 and -1.59<x[1]<base.old_study.PRE:
                self.calls['real_context_queries']+=1
                new,d=supported(self.goals,self.tree,old.cue(x,q,ref,self.model['home']),state)
                if new is not None:
                    self.selected=new;state[27:31]=new;self.pending=False;self.calls['chosen_goal']+=1
                    self.trace.append(dict(tick=self._clock,goal=(new*old.GOAL_SCALE).tolist(),encoder_support=d,packet=np.asarray(x).tolist()))
                else:self.calls['no_joint_supported_goal']+=1
            if self.selected is not None:
                u,d=repair.rate_at(self.tree,self.model,state);self.dist.append(d)
                if u is None:self.calls['outside_support']+=1
                else:
                    self.calls['interpolated_rate']+=d>=1e-10;self.calls['exact_training_state']+=d<1e-10
                    gain=float(np.clip((1.85-d)/.45,0.,1.));z=incumbent*(1.-gain)+gain*u
                    output=u if d<1e-10 else np.clip((np.clip(ref+stride*z,lo,hi)-ref)/stride,-.8,.8)
                if key is None:key=q[:5]
        self.sense.u1=output[:5].copy();self._clock+=1
        return output,key,s


@contextmanager
def assignment(p):
    deck=p['decks']['wide'];folder=ROOT/'wide-context';folder.mkdir(exist_ok=True,parents=True)
    s=folder/'active-plan.json'
    if not s.exists():_write(s,deck)
    elif _read(s)!=deck:raise ValueError('Different prospective exam')
    with patch.object(L,'ROOT',folder),patch.object(L,'N',N),patch.object(L,'seal',lambda:dict(full_active=deck)):
        yield


def run(role):
    p=seal();actor=old.Probe(None)
    if role!='base':
        with np.load(repair.MODEL) as a,np.load(old.MODEL) as g:
            actor=(SupportFirst if role=='support-first' else base.Autonomous)(dict(a),dict(g))
    runner=base.old_study.direct_center.center.direct;dest=ROOT/f'{role}.json.gz'
    if dest.exists() and any(r['tt386']['policy_sha256']!=actor.policy_hash for r in _read(dest)['rows']):
        raise ValueError('Cannot append new direct controller under same name')
    def act(*args,**kw):
        row=runner.play(actor)(*args,**kw)
        row['tt420']=dict(protocol_sha256=_hash(PLAN),public_goal_choice=actor.trace if role!='base' else [],scope=role)
        return row
    with (assignment(p),patch.object(G,'ContinuePlayer',runner.Checkpoint),patch.object(MP,'play',act),
          patch.object(MP,'DeepField',lambda *args,**k:None)):
        runner.benchmark.play(base.SOURCE,dest,'mixed')
    r=L.h.finished(dest,N)
    if any(x['searches'] or x['planner'] or x['tt386']['candidate_rollouts'] for x in r['rows']):
        raise ValueError('Near-side teacher or candidate loop escaped')
    return r


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('role',choices=('seal',*MODES));k=ap.parse_args().role
    seal() if k=='seal' else run(k)
