"""Direct physical-response residual under full qualified TT478 play."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt482_measured_actuation as response
from . import tt475_impact_policy as base, tt478_short_footwork as rival
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=response.ROOT;PLAN=ROOT/'protocol.json';BASE=ROOT/'native-controls.json.gz';SUB=ROOT/'response-subspace.json'
M=base.M;SEED=4821204;D=50;MAX=.47;N=dict(practice=16,valid=8,held=24,reserve=16)
ORIGINAL_DRAW=M.draw


def draw(card,j):
    if j and 'future_seed' in card:return ORIGINAL_DRAW(dict(card,reply_seed=card['future_seed']),j)
    return ORIGINAL_DRAW(card,j)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed protected physical response/court')
        return p
    if not _read(response.PLANT)['advance']:raise ValueError('Measured short actuation did not pass disjoint body evaluation')
    pool,raw=base.match.measured();_,_,seeds,deny,bounds,_=pool.reference.candidate_pool();P=set(M.G.manifests(before=482))
    for d in ROOT.parent.glob('tt4[345678][0-9]_*'):
        if d==ROOT:continue
        for name in ('*plan.json','*starts.json','**/protocol.json','streak-*.json.gz','witness.json.gz'):P.update(d.glob(name))
    for f in P:
        for q in M.G.fresh.records(_read(f)):
            j=q.get('id',q.get('release'))
            if isinstance(j,int):deny.add(j)
            seeds.update(q[k] for k in ('seed','reply_seed') if isinstance(q.get(k),int))
    def fp(j):return digest_json({k:v for k,v in pool.rotate(raw[j]).items() if k!='id'})
    used={fp(i) for i in deny if i in raw};ids=[]
    for i in sorted(pool.eligible(raw,deny,bounds)):
        if i%16==2 and fp(i) not in used:ids.append(i);used.add(fp(i))
    rng=np.random.default_rng(SEED);rng.shuffle(ids)
    def rs():
        while (n:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(n);return n
    rounds={}
    for name,n in N.items():
        cards=[]
        for width in ('compact','lateral'):
            q,ids=ids[:32],ids[32:]
            if len(q)!=32: raise ValueError('Fresh independent releases exhausted')
            a=[dict(pool.card(j,'full',i,rs()),opening='random',profile='reach',exposure=width,reply_seed=rs()) for i,j in enumerate(q)]
            a.sort(key=lambda z:ORIGINAL_DRAW(z,0)[0]);
            for part in np.array_split(np.arange(32),4):cards.extend(a[int(j)] for j in rng.choice(part,n//8,replace=False))
        rng.shuffle(cards); cards=[dict(q,index=i) for i,q in enumerate(cards)];
        rounds[name]=dict(assessment=cards,shots={str(q['id']):pool.rotate(raw[q['id']]) for q in cards})
    extra=[dict(q,future_seed=rs()) for q in rounds['practice']['assessment'][:4]]
    p=dict(schema='tt482-measured-response-protected-whole-point-learning',rounds=rounds,extra_lotteries=extra,
           training='Use a release-disjoint measured joint response model and synthesize public current optical/task effects. '
                    'Construct motor search coordinates from actual TT478 baseline frames, using known legal vs terminal-fault '
                    'windows only offline. Three fixed search coordinates favor attainable correction on failures and suppress '
                    'interference over already-paid plain motor commands. Their application uses continuous current state.',
           paired_outcomes='Every signed trial starts a fresh real physical whole point, paired by identical first launch and draw law. '
                           'The first two assigned release lotteries also have independently assigned later draws for downstream robustness. '
                           'A real official near win is +1 on a legal landing even without a powered far answer. Only valid receipts pay.',
           limits='No model state, rollout, search, fixed stroke tape, scorer flag, point clock, or next target is used to issue actions. '
                  'The paired measured body response, calibrated blade geometry, current stereo and encoders determine one bounded direct correction.',
           pins={str(f):_hash(f) for f in (Path(__file__),response.PLANT,Path(M.__file__),Path(rival.__file__),base.actuator.board.MAP,
                  M.G.FEEDS,base.raw_policy.lesson.MODEL,M.continued.ENTRY)})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p)
    print('TT482 evidence roster',[(k,[c['id'] for c in v['assessment']]) for k,v in rounds.items()],flush=True);return p


@lru_cache(maxsize=1)
def plant():return np.asarray(_read(response.PLANT)['body_rate_gain'])


def transform(x,q,past):
    if x is None or past is None or not -1.61<x[1]<-.70 or x[4]>-1.12:return None
    board,_=base.body();a,b=board.predict([q,past]);gap=x[:3]-a[:3]; speed=(a-b)*60.;
    activate=base.smooth((.90-gap[1])/.20)*base.smooth((gap[1]+.125)/.18)*base.smooth((1.635+x[1])/.16)
    if activate<.018:return None
    early=base.smooth((gap[1]-.14)/.59);lateral=np.clip(gap[0]/.24,-2,2);vertical=np.clip(gap[2]/.18,-2,2)
    z=np.clip([1.,early,lateral,vertical,x[3]/1.5,x[5]/1.45,early*lateral,(1.-early)*vertical,speed[1]/.75,speed[2]/.90],-2.,2.)
    # Mapping acquired from real signed control sequences. One current-state inverse, no forward ball query.
    J=base.actuator.blade_jacobian(board,np.asarray(q));R=(J@plant())/np.array([.56,1.,.85,1.75,2.14])[:,None];
    L=np.linalg.solve(R.T@R+.22*np.eye(5),R.T);return activate*np.einsum('ij,k->ikj',L,z).reshape(5,D)


class Actor(base.BASE):
    LIVE=[];VECTOR=None
    def __init__(self,w,field):
        self.main=not self.LIVE;self.LIVE.append(self);self.impulse=[];super().__init__(w,field)
    def command(self,x,q,ref,stride,lo,hi):
        past=self.prev_q;u,k,p=super().command(x,q,ref,stride,lo,hi)
        if not self.main or self.VECTOR is None:return u,k,p
        B=transform(x,q,past)
        if B is None:return u,k,p
        d=B@self.VECTOR;l=np.maximum(-MAX,np.maximum(-.8-u[:5],(lo[:5]-ref[:5])/stride[:5]-u[:5]));
        h=np.minimum(MAX,np.minimum(.8-u[:5],(hi[:5]-ref[:5])/stride[:5]-u[:5]));z=np.clip(d,l,h)
        if np.max(abs(z))>.012:self.impulse.append(dict(tick=self.t,delta=z.tolist()))
        u=u.copy();u[:5]+=z;self.rows[-1][4]=u.tolist();return u,k,p


def play(c,s,v=None):
    Actor.LIVE=[];Actor.VECTOR=np.asarray(v) if v is not None else None;log=[]
    field=base.raw_policy.Player(_read(base.raw_policy.lesson.MODEL));
    with rival.enabled(log),patch.object(M,'Actor',Actor),patch.object(M,'draw',draw):
        g=M.play(M.WORLD[0],c,s,'proposal',field)
    g.update(impulse=Actor.LIVE[0].impulse,opponent_staging=log);return g


def task(job):
    k,c,s,v=job;t=process_time();g=play(c,s,v)
    return dict(key=k,id=c['id'],lottery=c.get('future_seed'),game=g,cpu_s=process_time()-t)


def batch(path, jobs, cores, signature=None):
    p=seal();a=_read(path) if path.exists() else dict(plan=_hash(PLAN),signature=signature,rows=[])
    if a['plan']!=_hash(PLAN) or a['signature']!=signature:raise ValueError('Changed dose/checkpoint')
    have={r['key']:r for r in a['rows']};todo=[j for j in jobs if j[0] not in have]
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=M.worker,initargs=(tuple(cores),)) as w:
            for q in w.imap_unordered(task,todo,chunksize=1):
                have[q['key']]=q;a['rows']=[have[j[0]] for j in jobs if j[0] in have];_write(path,a)
                print('TT482 real',path.stem,q['key'],q['game']['own'],q['game']['far'],len(q['game']['impulse']),flush=True)
    return a


def controls(cores):
    p=seal();jobs=[]
    for k in ('practice','valid'):
        d=p['rounds'][k];cards=d['assessment'];
        if k=='practice':cards=cards+p['extra_lotteries']
        for c in cards:
            tag='reissued' if 'future_seed' in c else k;jobs.append((f"{tag}/{c['id']}",c,d['shots'][str(c['id'])],None))
    return batch(BASE,jobs,cores)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('step',choices=('seal','controls'));a.add_argument('--cores',nargs='+',type=int,default=[4]);r=a.parse_args()
    if r.step=='seal':seal()
    else:controls(r.cores)
