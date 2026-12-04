"""Reward-based continuation of the original DeepField, under the qualified TT478 court."""
from argparse import ArgumentParser
from contextlib import nullcontext
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt487_teacher_residual as raw, tt482_measured_actuation as plant, tt475_impact_policy as body
from . import tt462_streak_match as match, tt478_short_qualification as qual
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt490_deep_reward');PLAN=ROOT/'protocol.json';W=raw.source.motor
SEED=4901204;N={'p1':16,'p2':16,'held':24,'reserve':16};RANGE=(-1.605,-.52)


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Changed real direct base, physical course, or answer model')
        return p
    report=qual.ROOT/'qualification-results.json';s=_read(report)
    if not(s['enough_and_observed_rate'] and s['variation_retained']):raise ValueError('Opponent is not physically qualified')
    bank,raw_shot=match.measured();_,_,seeds,deny,bounds,_=bank.reference.candidate_pool();paths=set(W.G.manifests(before=490))
    for d in ROOT.parent.glob('tt4[3456789][0-9]_*'):
        if d==ROOT:continue
        for k in ('*plan.json','**/protocol.json','native.protocol.json','*starts.json','*allocation.json','**/streak-*.json.gz','**/witness.json.gz'):
            paths.update(d.glob(k))
    paths.update([raw.source.MP.BANK.with_suffix('.json')]);
    for f in paths:
        p=_read(f)
        for r in W.G.fresh.records(p):
            i=r.get('id',r.get('release'))
            if isinstance(i,int):deny.add(i)
            seeds.update(r[k] for k in ('seed','reply_seed') if isinstance(r.get(k),int))
    def fp(i):return digest_json({k:v for k,v in bank.rotate(raw_shot[i]).items() if k!='id'})
    used={fp(i) for i in deny if i in raw_shot};eligible=[]
    for i in sorted(bank.eligible(raw_shot,deny,bounds)):
        if i%16==5 and fp(i) not in used:used.add(fp(i));eligible.append(i)
    rng=np.random.default_rng(SEED);rng.shuffle(eligible)
    def rn():
        while (i:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(i);return i
    d={}
    for scope,n in N.items():
        cards=[]
        for width in ('compact','lateral'):
            capacity=n//2
            a,eligible=eligible[:capacity],eligible[capacity:]
            if len(a)!=capacity:raise ValueError(f'Only {len(a)} assigned candidates remaining for {scope}/{width}; expected {capacity}')
            A=[dict(bank.card(i,'full',j,rn()),index=j,opening='random',profile='reach',exposure=width,reply_seed=rn()) for j,i in enumerate(a)]
            A.sort(key=lambda x:W.draw(x,0)[0]);
            for q in np.array_split(np.arange(capacity),4):cards.extend(A[int(j)] for j in rng.choice(q,n//8,replace=False))
        rng.shuffle(cards);cs=[dict(c,index=i) for i,c in enumerate(cards)];d[scope]=dict(assessment=cs,shots={str(c['id']):bank.rotate(raw_shot[c['id']]) for c in cs})
    orig=raw.seal();protected=[c for c in orig['held'] if (raw.ROOT/f"held-{c['id']}-raw.json.gz").exists() and
                       _read(raw.ROOT/f"held-{c['id']}-raw.json.gz")['summary']['opening']==1.]
    rng.shuffle(protected);protected=protected[:6]
    protect=dict(assessment=protected,shots={str(c['id']):orig['shots'][str(c['id'])] for c in protected})
    p=dict(schema='tt490-continued-native-absolute-pose-reward',rounds=d,protected=protect,seed=SEED,
           old_role='Keep original TT487 raw DeepField (not its TT487 distilled residual) unmodified. Each point uses the same public optical/encoder extraction and qualified TT478.',
           acquisition='Two 16-start real, independent practice blocks. A small number of exact live cue pairs from each full direct block explore distinct signed pose directions. '
                       'Repeat only current visible inward closed-loop commands until this receive has passed, then return to the live incumbent for all later motions '
                       'and native termination. Select physical failures plus prospectively allocated paid controls. No teacher, planner, native contact pose or lookahead enters the near learner.',
           transfer='Fresh TT478 complete streaks, separately preserved historical exact first-paid controls excluded from reward training. '
                    'Count every legitimate near return, also when the far side cannot answer. No fake score when actual delivery is unavailable, and no held tuning.',
           pins={str(f):_hash(f) for f in (Path(__file__),Path(raw.__file__),Path(raw.local.court.__file__),Path(raw.local.partner.__file__),
                  raw.PLAN,raw.source.MP.BANK,report,qual.ROOT/'qualification-native-audit.json',plant.PLANT,body.actuator.board.MAP)})
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,p);print('TT490 sealed',[(k,[s['id'] for s in v['assessment']]) for k,v in d.items()],flush=True);return p


@lru_cache(maxsize=1)
def dynamics():return np.asarray(_read(plant.PLANT)['body_rate_gain'])/12.


def feature(x,q,past,ref,target):
    board,_=body.body();z,older=board.predict([q,past if past is not None else q]); m=(z-older)*60.
    X=np.asarray(x);g=X[:3]-z[:3];
    return np.clip(np.array([X[0]/.24,(X[2]-1.10)/.23,X[3]/1.30,(X[4]+3.7)/1.80,X[5]/1.45,g[0]/.24,g[2]/.20,
                   z[3]/.42,z[5]/.42,q[0]/.65,m[0]/1.45,m[2]/1.40,np.max(abs(target[:5]-q[:5]))/.38]),-4.,4.)


def pose_delta(x,q,weights):
    if x is None or not RANGE[0]<x[1]<RANGE[1] or x[4]>-1.04:return np.zeros(5)
    board,_=body.body();z=board.predict(q)[0]; g=x[:3]-z[:3]
    h=body.smooth((1.03-g[1])/.26)*body.smooth((g[1]+.12)/.17)*body.smooth((1.645+x[1])/.16)
    if h<.018:return np.zeros(5)
    early=body.smooth((g[1]-.24)/.55);late=1.-early;
    # Early lateral displacement points with or against the measured gap. The
    # second basis changes sagittal motion/face with current closure. Neither
    # channel represents a remembered trajectory or time-to-contact.
    lateral=np.tanh(g[0]/.11); A,B=np.asarray(weights)
    desired=h*np.array([A*(.035+.057*early)*lateral,B*.054*late,B*(.021+.056*late),A*.017*lateral,-B*.100*late])
    if not np.any(desired):return np.zeros(5)
    sens=body.actuator.blade_jacobian(board,np.asarray(q))@dynamics();units=np.array([.048,.055,.055,.14,.14])
    G=sens/units[:,None];v=np.linalg.solve(G.T@G+.18*np.eye(5),G.T@(desired/units))
    return np.clip(dynamics()@v,-.235,.235)


class Cue:
    def __init__(self):self.armed=True;self.key=None;self.number=0
    def check(self,x,q,last,ref,target):
        if x is None:return None
        if x[1]>-.36 or x[4]>.88 and x[1]>-1.13:self.armed=True;self.key=None;return None
        if self.armed and -.97<x[1]<-.51 and x[4]<-1.1:
            self.armed=False;self.key=feature(x,q,last,ref,target);self.number+=1;return self.key
        return None


class Actor:
    """Behavior is an absolute DeepField pose with an optional public feedback increment."""
    ACTIVE=[];READER=None;PULSE=None
    def __init__(self,role):
        self.raw=raw.Observation();self.last=None;self.cue=Cue();self.cpu=0.;self.calls=0
        self.rows=[];self.anchors=[];self.moves=[];self.ACTIVE.append(self)

    def command(self,x,q,ref,stride,lo,hi):
        from time import process_time
        start=process_time();d=self.raw.base(x,q).copy();u=np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8);tick=self.calls
        key=self.cue.check(x,q,self.last,ref,d);self.last=q.copy();p=self.PULSE
        if key is not None:self.anchors.append(dict(tick=tick,key=key.tolist(),n=self.cue.number))
        a=np.zeros(2)
        if self.cue.key is not None and x is not None and x[4]<-1.04 and RANGE[0]<x[1]<RANGE[1]:
            if p is not None and self.cue.number==p[0] and tick>=p[1]:a=np.asarray(p[2])
            elif self.READER is not None:a=self.READER(self.cue.key)
        z=pose_delta(x,q,a) if np.any(a) else np.zeros(5)
        w=u
        if np.any(z):
            d1=d.copy();d1[:5]+=z;w=np.clip((np.clip(d1,lo,hi)-ref)/stride,-.8,.8)
            if np.max(abs(w-u))>.008:self.moves.append(dict(tick=tick,n=self.cue.number,weights=a.tolist(),d=(w-u).tolist(),setpoint=z.tolist()))
        self.rows.append(dict(tick=tick,nominal=d.tolist(),pose_offset=z.tolist(),active=a.tolist(),cue=self.cue.number))
        self.cpu+=process_time()-start;self.calls+=1;return w


def native(c,s,model=None,pulse=None):
    from .tt490_reward_fit import Response
    Actor.ACTIVE=[];Actor.READER=staticmethod(Response(model)) if model is not None else None;Actor.PULSE=pulse
    with (patch.object(raw.source,'far',raw.local.partner),patch.object(raw.local.court.actor,'Player',Actor)):
        r=raw.local.court.native(c,s,'raw')
    a=Actor.ACTIVE[0];r['record'].update(anchored=a.anchors,adjustment=a.moves,nominal=a.rows);return r


def trial(z):
    key,c,s,m,v=z;r=native(c,s,m,v);return dict(key=key,card=c,row=r)


def batch(path,jobs,cores,sign=None):
    p=seal();a=_read(path) if path.exists() else dict(plan=_hash(PLAN),sign=sign,rows=[])
    if a['plan']!=_hash(PLAN) or a['sign']!=sign:raise ValueError('Changed direct course or carried checkpoint')
    prev={r['key']:r for r in a['rows']};todo=[z for z in jobs if z[0] not in prev]
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=W.worker,initargs=(tuple(cores),)) as w:
            for x in w.imap_unordered(trial,todo,chunksize=1):
                prev[x['key']]=x;a['rows']=[prev[z[0]] for z in jobs if z[0] in prev];_write(path,a)
                s=x['row']['summary'];print('TT490',path.stem,x['key'],s['legal'],s['powered'],s['offers'],flush=True)
    return a


def practice(stage,cores,model=None):
    p=seal()['rounds'][stage];a=[(str(c['id']),c,p['shots'][str(c['id'])],model,None) for c in p['assessment']]
    return batch(ROOT/f'{stage}-native.json.gz',a,cores,digest_json(model) if model is not None else None)


if __name__=='__main__':
    o=ArgumentParser(description=__doc__);o.add_argument('stage',choices=('seal','p1'));o.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=o.parse_args()
    if a.stage=='seal':seal()
    else:practice(a.stage,a.cores)
