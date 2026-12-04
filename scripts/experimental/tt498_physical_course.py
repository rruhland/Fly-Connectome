"""One bounded additional physical acquisition, then complete independent points."""
from argparse import ArgumentParser
from collections import Counter, deque
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt498_public_horizon as model
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


ROOT=model.ROOT
DECK=ROOT/'physical-protocol.json'
ALLOC=ROOT/'allocation.json'
BASE=ROOT/'native-practice.json.gz'
CUT=ROOT/'physical-cuts.json'
BRANCH=ROOT/'physical-alternatives.json.gz'
PERSIST=ROOT/'prospective-persistence.json'
AUDIT=ROOT/'acquired-identification.json'
FIT=ROOT/'acquired-actor.json'
EXAM=ROOT/'native-complete-exam.json.gz'
SCORE=ROOT/'native-complete-results.json'
P=model.direct
W=model.handoff
CHOICES=[[-1.05,0.],[1.05,0.],[0.,-1.05],[0.,1.05]]
SEED=4989061


def seal():
    model.seal();ROOT.mkdir(parents=True,exist_ok=True)
    if DECK.exists():
        q=_read(DECK)
        if any(_hash(Path(f))!=h for f,h in q['pins'].items()):raise ValueError('Changed prospective physics control')
        return q
    d=P.raw.source.direct.lesson.prior.seal(ALLOC,Path(__file__),SEED,15,1000)
    draws={k:[] for k in ('practice','exam')};q0=d['assessment']
    for width in ('compact','lateral'):
        a=[z for z in q0 if z['exposure']==width]
        draws['practice']+=a[::2];draws['exam']+=a[1::2];
    p=dict(schema='tt498-new-signed-late-curated-acquisition-unselected-complete-exam',
           pins={str(f):_hash(f) for f in (Path(__file__),ALLOC,model.PLAN,model.OUT,model.DATA,model.replay.OUT)},
           stages=draws,shots=d['shots'],directions=CHOICES,
           method='Each acquisition release is first played as a full raw point. In each requested width, assign up to two '
                  'observed-stage misses and two legally paid controls from distinct releases according to release seed, '
                  'later first. Execute all four signs, adding the previously missing positive sagittal direction at this physically matched late cue. '
                  'No alternate phase or outcome-driven resampling. Preserve all original no-feed/misses, keep entire physical points.',
           progression='Re-evaluate one same predictor after adding all new ordinary/public signed experience, leaving out entire '
                       'release. On new signed groups, require at least two new powered returns and not one lost paid control. '
                       'The updated motion predictor must improve on predicting zero action effect at six and eight clocks. '
                       'The archive-positive persistence control is frozen before new data and enters the independent exam regardless '
                       'of new supervised learner performance. The latter enters only if its gate passes. No tuning on exam outcomes.',
           exam='All 12 preregistered starts, complete direct play under identical TT478 physical opponent. Pair chronological near scores, '
                'zero playable openings, unplayed opponent feeds, actual powered replies, and continuation. No teacher, future issued commands, '
                'native ball/pose or near simulator rollout at decision.')
    _write(DECK,p);return p


def paths(card,p):return p['shots'][str(card['id'])]


@lru_cache(maxsize=2)
def parameters(path):
    m=_read(path)
    if m['physics']!=_hash(DECK):raise ValueError('Selector is not the preregistered controller')
    fitness={k:np.asarray(v) for k,v in m['horizon'].items()};c,g=m['grade'];a,b=g
    return fitness,(np.asarray(c),(np.asarray(a),np.asarray(b))),m['method'],m['actions']


class Player(W.Actor):
    ALL=[]
    METHOD=None

    def __init__(self,role):
        super().__init__(role);self.take=[];self.history=deque(maxlen=2);self.prev_u=None;self.prev_q=None

    def command(self,x,q,ref,stride,lo,hi):
        if self.METHOD is None:return super().command(x,q,ref,stride,lo,hi)
        clock=process_time();d=self.raw.base(x,q).copy();b=np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8);
        if not np.array_equal(stride,model.STRIDE) or not all(np.array_equal(c,s) for c,s in zip((lo,hi),model.bound_example(),strict=True)):
            raise ValueError('Live encoder/reference units changed from archived calibration')
        late=self.watch.see(x,q,ref,d,self.calls)
        if self.n!=self.watch.cue.number:self.n=self.watch.cue.number;self.w=None
        for cue in late:
            self.anchor.append(cue)
            if cue['stage']!=W.LATE or self.prev_q is None:continue
            K,C,m,options=parameters(self.METHOD);x0=self.history[0] if len(self.history)==2 else None
            s=model.state(x,q,ref,self.prev_q,self.prev_u,x0,self.calls,d,lo,hi);
            ranks=[]
            for a in ([0.,0.],*options):
                path=model.predictions(s,K,a)[m];pr,_,_=model.grade(s,path,C)
                ranks.append(dict(action=a,estimate={m:{'pay':pr}}))
            best=model.choose(ranks,m);self.w=np.asarray(best['action']);
            self.take.append(dict(tick=self.calls,ordinal=self.n,ranks=[r['estimate'][m]['pay'] for r in ranks],choice=best['action']))
        if self.w is not None and np.any(self.w) and x is not None and self.watch.cue.key is not None:
            d[:5]+=P.pose_delta(x,q,self.w)
        o=np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8)
        if np.max(abs(o-b))>.008:self.moves.append(dict(tick=self.calls,n=self.n,delta=(o-b).tolist(),active=self.w.tolist()))
        self.history.append(None if x is None else np.asarray(x).copy());self.prev_u=o.copy();self.prev_q=q.copy()
        self.cpu+=process_time()-clock;self.calls+=1;return o


def play(j):
    k,c,s,branch,f=j;Player.ALL=[];Player.METHOD=f;Player.BRANCH=branch;Player.RULE=None
    with (patch.object(P.raw.source,'far',P.raw.local.partner),patch.object(P.raw.local.court.actor,'Player',Player)):
        r=P.raw.local.court.native(c,s,'raw')
    a=Player.ALL[0];r['record'].update(cues=a.anchor,adjustment=a.moves,new_decisions=a.take)
    return dict(key=k,card=c,row=r)


def batch(file,jobs,cores,tag):
    p=seal();p0=_hash(DECK);d=_read(file) if file.exists() else dict(plan=p0,tag=tag,rows=[])
    if d['plan']!=p0 or d['tag']!=tag:raise ValueError('Attempted to resume a different physical enrollment or controller')
    existing={q['key']:q for q in d['rows']};todo=[j for j in jobs if j[0] not in existing];
    if todo:
        with get_context('spawn').Pool(len(cores),initializer=P.W.worker,initargs=(tuple(cores),)) as workers:
            for q in workers.imap_unordered(play,todo,chunksize=1):
                existing[q['key']]=q;d['rows']=[existing[j[0]] for j in jobs if j[0] in existing];_write(file,d)
                s=q['row']['summary'];print('TT498',file.stem,q['key'],s['legal'],s['powered'],s['offers'],flush=True)
    return d


def controls(rows):
    candidates=[];exposure=Counter();B={q['card']['id']:q for q in rows}
    for i,r in B.items():
        c=r['card'];z=r['row']['record'];w=c['exposure'];A=rally_outcomes(z['events']);
        for leg,a in enumerate(A):
            st,end,_,_,_=model.replay.by_received(z,leg)
            ones=[v for v in z['cues'] if st<=v['tick']<end and v['stage']==W.LATE]
            if not ones:continue
            v=ones[0];exposure[w+('_paid' if a['legal'] else '_miss')]+=1
            candidates.append(dict(id=i,exposure=w,leg=leg,paid=a['legal'],key=digest_json([SEED,i,leg]),cue={W.LATE:v},
               actual_touched_s=None, touched=False, arrived=P.raw.source.direct.lesson.prior.arrival(z['events'],z['placements']['delivered'][leg])))
    keep=[];used=set()
    for w in ('compact','lateral'):
        for paid in (False,True):
            I=sorted((z for z in candidates if z['exposure']==w and z['paid']==paid),key=lambda z:(z['leg']==0,z['key']))
            out=[]
            for v in I:
                if v['id'] in used:continue
                used.add(v['id']);out.append(v)
                if len(out)==2:break
            keep+=out
    return dict(plan=_hash(DECK),baseline=_hash(BASE),availability=dict(exposure),picks=keep,seen=candidates)


def checkpoint(path,h,g,which,action):
    b=model.strike.normalize(dict(physics=_hash(DECK),horizon=h,grade=g,method=which,actions=action));
    if path.exists() and _read(path)!=b:raise ValueError('Attempted refit of a frozen reported controller')
    if not path.exists():_write(path,b)


def acquire(cores):
    p=seal();d=model.make_data();a0=model.replay.run();
    checkpoint(PERSIST,model.fit(d),model.outcome(a0,None),'persistence',W.OPTIONS)
    practice=p['stages']['practice'];B=batch(BASE,[(str(q['id']),q,paths(q,p),None,None) for q in practice],cores,'raw')
    C=controls(B['rows']);
    if CUT.exists() and _read(CUT)!=C:raise ValueError('Changed exact practice receipts')
    if not CUT.exists():_write(CUT,C)
    cards={q['id']:q for q in practice};J=[]
    for v in C['picks']:
        i=v['id'];n,t=[v['cue'][W.LATE][s] for s in ('n','tick')];c=cards[i]
        for k,sign in enumerate(CHOICES):J.append((f'{i}/{k}',c,paths(c,p),(n,W.LATE,sign),None))
    return B,C,batch(BRANCH,J,cores,_hash(CUT))


def fitted():
    old=model.make_data();cos=model.replay.run();B=_read(BASE);C=_read(CUT);A=_read(BRANCH);p=seal();d=model.array
    q0={q['card']['id']:q['row']['record'] for q in B['rows']};new=[];signed=[]
    for i,g in q0.items():
        P0=g['public_demonstration'];
        for t,s in enumerate(P0):
            x=s['x']
            if t<2 or x is None or not -.1>x[1]>-1.43 or x[4]>-1.1 or t%2:continue
            st=model.public_state(P0,t);q,x=model.view(P0,t)
            if q[0] is not None and x[0] is not None:
                old['factual'].append(dict(id=i,t=t,body_key=model.nominal_key(st),camera_key=model.optical_key(st),q=q,x=x,
                    now=st['x'],persistence=(st['q']-st['previous'])[:5]))
        for leg,o in enumerate(rally_outcomes(g['events'])):
            t,phase=model.replay.existing(g,leg)
            if t is not None:cos['factual'].append(dict(source='fresh-practice',id=i,**model.replay.record(g,leg,t,phase)))
    Z={q['key']:q['row']['record'] for q in A['rows']}
    for case in C['picks']:
        i,leg=case['id'],case['leg'];old_game=q0[i];t=case['cue'][W.LATE]['tick'];R=old_game['public_demonstration'];
        n=model.public_state(R,t);q0x,x0=model.view(R,t);r0=model.replay.record(old_game,leg,t,W.LATE)
        item=dict(id=i,leg=leg,stage=W.LATE,origin=n,body=q0x,camera=x0,control=r0,nominal_u=R[t]['u'],options=[])
        for k,a in enumerate(CHOICES):
            z=Z[f'{i}/{k}'];v=z['public_demonstration'];audit=model.enrolled.bridge(old_game,z,case,W.LATE)
            q1,x1=model.view(v,t);r=dict(option=k,setpoint=a,**model.replay.record(z,leg,t,W.LATE,r0['shared_frame']));
            key,_=model.direct_key(n,a);item['options'].append(dict(row=r,body=q1,camera=x1,now_command=v[t]['u'],key=key,
                pair_delta=[None if w is None or o is None else (o-w) for w,o in zip(q0x,q1,strict=True)],
                actual_motion=audit['actual_command_max']))
        new.append(item);old['paired'].append(item)
    r=[]
    for i in sorted({k['id'] for k in new}):r+=model.fold(old,cos,i)
    z=model.strike.normalize(model.summarize(r));S=z['totals']['learned'];E=z['body_error'];
    mot=all(E.get(str(k),{}).get('learned',{}).get('rms',1.)<E.get(str(k),{}).get('zero',{}).get('rms',0.) for k in (6,8));
    eligible=bool(mot and S['new_powered']>=2 and S['lost_legal']==0);
    R=model.strike.normalize(dict(physics=_hash(DECK),data=_hash(BRANCH),motion=mot,chosen=eligible,summary=z,folds=r,acquired=new));
    _write(AUDIT,R)
    if eligible:checkpoint(FIT,model.fit(old),model.outcome(cos,None),'learned',CHOICES)
    print('TT498 revised release-out',eligible,z['totals'],flush=True);return eligible


def exams(cores):
    p=seal();deb=fitted();roles=dict(raw=None,persistence=PERSIST)
    if deb:roles['learned']=FIT
    J=[(f"{q['id']}/{role}",q,paths(q,p),None,str(path) if path is not None else None) for q in p['stages']['exam'] for role,path in roles.items()];
    tape=batch(EXAM,J,cores,{a:None if path is None else _hash(path) for a,path in roles.items()});R={};
    for role in roles:
        records=[]
        for q in tape['rows']:
            i,r=q['key'].split('/')
            if r!=role:continue
            g=q['row']['record'];s=q['row']['summary'];O=rally_outcomes(g['events']);
            records.append(dict(id=int(i),width=q['card']['exposure'],legal=s['legal'],powered=s['powered'],no_feed=not O,
                opened=bool(O and O[0]['legal']),playable_zero=bool(O and not s['legal']),offers=s['offers'],
                winners=s['wins'],terminal=s['terminal'],applied=sum(np.any(t['choice']) for t in g['new_decisions']),
                material_receives=len({t['n'] for t in g['adjustment']}),calls=len(g['actions'])))
        a=[r['legal'] for r in records];R[role]=dict(n=len(records),rows=records,med=np.median(a),**{k:sum(z[k] for z in records) for k in
            ('legal','powered','no_feed','opened','playable_zero','winners','applied','material_receives','offers')})
    result=model.strike.normalize(dict(plan=_hash(DECK),physical=_hash(EXAM),roles=R));_write(SCORE,result);print('TT498 full',[(k,{j:v for j,v in a.items() if j!='rows'}) for k,a in result['roles'].items()],flush=True);return result


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('acquire','fit','exam','all'));s.add_argument('--cores',nargs='+',type=int,default=[2,4]);a=s.parse_args()
    if a.stage in ('acquire','all'):acquire(a.cores)
    if a.stage=='fit':fitted()
    if a.stage in ('exam','all'):exams(a.cores)
