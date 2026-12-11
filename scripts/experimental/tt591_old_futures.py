"""Retained full arm skill under preassigned natural futures after the old opening."""
from argparse import ArgumentParser
from math import ceil
from pathlib import Path
from statistics import median
from time import process_time, perf_counter
from unittest.mock import patch
import os

import numpy as np

from . import tt585_whole_course as E, tt588_earn_once as O
from . import tt583_incoming_audit as physical
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt591_old_futures');PLAN=ROOT/'protocol.json'
SEED=5911911;ROLES=('stock','opener');S=E.A.S
DRAW=E.A.DRAW


def source(p,i,role):
    return _read(Path(p['parents'][i]['sources'][role]['file']))


def reply_seed(seed,point):
    return int(np.random.default_rng([seed,point,59137]).integers(1,2**30))


def law(card,leg,seed,point):
    # The original serve and first physically playable reply remain unchanged
    # on every legitimate carry. Only ordinary later requests are re-drawn.
    return DRAW(card if seed is None or not leg else dict(card,reply_seed=reply_seed(seed,point)),leg)


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True);ep=E.check();op=O.check();rng=np.random.default_rng(SEED)
    parents=[];used=set()
    for i,c in enumerate(ep['old']):
        stock=E.path('old',i,'base');opened=O.ROOT/f'retention-{i:02d}-earned.json.gz'
        a,b=_read(stock),_read(opened)
        if a['id']!=c['id']or op['prior']['retention'][i]['id']!=c['id']:
            raise ValueError('The two old whole-game populations differ')
        d,k,_=E.context(ep,'old',i)
        S.match.verify_stream(a,d,k);S.match.verify_stream(b,d,k)
        first=next(j for j,q in enumerate(a['points'])if q['offers'])
        other=next(j for j,q in enumerate(b['points'])if q['offers'])
        if first!=other:raise ValueError('Original role first-playable point differs')
        x,y=a['points'][first],b['points'][first]
        if physical.arrival_hash(physical.incoming(x,0))!=physical.arrival_hash(physical.incoming(y,0)):
            raise ValueError('Original roles have different first incoming balls')
        used.update(q['card'][key]for z in (a,b)for q in z['points']for key in ('seed','reply_seed'))
        futures=[]
        for j in range(3):
            while(seed:=int(rng.integers(1,2**30)))in used:pass
            used.add(seed)
            targets=[list(law(x['card'],leg,seed,first))for leg in range(8)]
            if targets[0]!=list(DRAW(x['card'],0)):raise ValueError('First request changed')
            futures.append(dict(index=j,seed=seed,first_eight_requests=targets))
        parents.append(dict(index=i,id=c['id'],width=x['card']['exposure'],first_playable_point=first,
            original={r:z['returns']for r,z in zip(ROLES,(a,b),strict=True)},futures=futures,
            sources={r:dict(file=str(f),sha256=_hash(f))for r,f in zip(ROLES,(stock,opened),strict=True)}))
    files=[Path(__file__),E.PLAN,O.PLAN,O.T.FINAL,O.M.BASIS,Path(O.__file__),
        Path(O.M.__file__),Path(O.C.__file__),Path(E.A.roi.__file__),Path(S.C.speed.__file__),
        Path(S.C.NEAR.local.partner.__file__),Path(S.C.plan.__file__),S.V.CAM_CHECKPOINT]
    files.extend(Path(v['file'])for c in parents for v in c['sources'].values())
    p=dict(schema='tt591-old12-full-streak-conditional-futures-v1',seed=SEED,parents=parents,
        old=ep['old'],old_origins=ep['old_origins'],roles=ROLES,pins={str(f):_hash(f)for f in files},
        design='All twelve previously scored, deliberately strong old sentinels, three sealed natural later-reply streams each, '
            'literal TT553 and frozen TT588 opening splice then its continuously observed TT553. All72 run regardless of opening or score. '
            'Original full controls reuse independently exact TT585 stock and actual TT588 old-role archives. One original full parity per width/role precedes new draws.',
        requests='Original measured serve cards, serve seeds, first physical reply and legitimate win/let/no-feed carry schedule remain fixed. '
            'After each near stroke, the ordinary TT478 request1+ uses the sealed alternate stream, with point-keyed reply_seed. '
            'A carry first request remains original because request0 uses original card.seed. The real request time is never delayed until reward. '
            'No state edit, forced contact, selected request, retry or ad hoc point joining. TT478 physically solves every reply.',
        actors='Original30Hz stereo,60Hz encoders, true reference and causal internal feedback, exact TT546ROI/TT510. '
            'Opener receives the same ordinary public legal-award feed as released TT588; TT553 observer runs throughout. '
            'No new weights, repair selection, near search, seed, width, leg, request, native state or future observation enters either actor.',
        proof='Original source full actions/events/placements/counts/terminal exactly match on two parents per role. '
            'For every alternate, first incoming, role-specific opening contact/separation/official award and signed prefix are checked against that role source. '
            'TT588 intentionally differs from stock opening; do not claim its motor prefixes are mutually equal. Exceptions stay enrolled without resampling.',
        endpoint='Complete first-playable natural point and whole legitimate win-carry streak separately. Original24k native clocks retained. '
            'Report all outcomes, censors, actual request checks, next offers/answers, parent-level medians and historical53/36 repeat rates. '
            'Thirty-six futures are clustered within12 old starts, not36 new population releases, and do not relax strict exact-history retention.',
        estimated_cost='About10to18processCPUminutes for72native streaks plus4source parity streams, on cores0/4; no further seeds or parameter variants.')
    _write(PLAN,p);return p


def check():
    p=_read(PLAN)
    for f,h in p['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'TT591 sealed source changed:{f}')
    return p


def context(p,i):
    c=p['old'][i];return p['old_origins'][c['key']],c['original_index']


def path(i,j,role):return ROOT/f'old-{i:02d}-future-{j:02d}-{role}.json.gz'


def prefix(actual,original):
    u=physical.delivered(original,0);v=physical.delivered(actual,0)
    hit=u['near_contact'];sep=physical.separation(original,hit,'learner_racket')
    award=next((e for e in original['events']if e['kind']=='legal_return'and e.get('side')==1 and hit and e['time']>=hit['time']),None)
    edge=sep or hit or original['terminal'];n=ceil(edge['time']*60.-1e-7)
    checks=dict(incoming=physical.arrival_hash(physical.incoming(actual,0))==physical.arrival_hash(physical.incoming(original,0)),
        near_contact=v is not None and v['near_contact']==hit,
        separation=physical.separation(actual,None if v is None else v['near_contact'],'learner_racket')==sep,
        signed_through_separation=actual['actions'][:n]==original['actions'][:n],
        events_through_separation=[e for e in actual['events']if e['time']<=edge['time']]==[e for e in original['events']if e['time']<=edge['time']])
    actual_hit=None if v is None else v['near_contact']
    actual_award=next((e for e in actual['events']if e['kind']=='legal_return'and e.get('side')==1
        and actual_hit and e['time']>=actual_hit['time']),None)
    checks['official_opening_award']=actual_award==award
    if award:
        n2=ceil(award['time']*60.-1e-7)
        checks['signed_through_award']=actual['actions'][:n2]==original['actions'][:n2]
    requests=actual['placements']['requested'];request=next((r for r in requests if r['leg']==1),None)
    return dict(checks=checks,pass_all=all(checks.values()),original_opening_paid=award is not None,
        actual_opening_paid=actual_award is not None,first_incoming=physical.arrival_hash(physical.incoming(actual,0)),
        later_request_s=None if request is None else request['time_s'],
        later_request_before_award=None if request is None or actual_award is None else request['time_s']<actual_award['time'])


def episode(card,shot,j,count,role,basis,theta,seed):
    act=O.M.Player(np.zeros(O.M.DIM),basis)if role=='stock'else O.EarnOnce(theta,basis,count)
    public=[];command=act.command
    def observe(x,q,ref,*rails):
        u=command(x,q,ref,*rails)
        public.append(dict(t=len(public),x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist(),u=u.tolist()))
        return u
    act.command=observe
    rule=lambda c,leg:law(c,leg,seed,j)
    with patch.object(S.C.plan,'DRAW',rule):
        q=O.C.episode(card,shot,j,count,act)if role=='stock'else O.point(card,shot,j,count,act)
    if role=='stock':q['motor']=act.audit()
    q['public_control']=public
    q['request_audit']=dict(n=len(q['placements']['requested']),all_exact=all(
        list(rule(card,r['leg']))==r['target']for r in q['placements']['requested']))
    if not q['request_audit']['all_exact']:raise ValueError('Native far request departed from sealed stream')
    return q


def stream(p,i,j,role,basis,theta,parity=False):
    c=p['parents'][i];d,k=context(p,i)
    f=ROOT/f'parity-{i:02d}-{role}.json.gz'if parity else path(i,j,role)
    key=dict(protocol=_hash(PLAN),index=i,alternate=j,role=role,id=c['id'],parity=parity)
    z=_read(f)if f.exists()else dict(**key,points=[],returns=0,complete=False)
    if any(z[a]!=v for a,v in key.items()):raise ValueError('Different assigned role or stream')
    if z.get('censored'):return z
    S.match.verify_stream(z,d,k)
    while not(z['complete']or z.get('censored')):
        n=len(z['points']);card,shot=S.match.serve(d,k,n)
        seed=None if parity or n<c['first_playable_point']else c['futures'][j]['seed']
        q=episode(card,shot,n,z['returns'],role,basis,theta,seed)
        z['points'].append(q)
        if q['reason']=='timeout':z.update(censored=True,observed_returns=z['returns']+len(q['counted_times']))
        else:z.update(returns=q['closing_count'],complete=q['reason']=='arm_fault');S.match.verify_stream(z,d,k)
        if n==c['first_playable_point']:
            z['opening_audit']=prefix(q,source(p,i,role)['points'][n])
        if parity and not z.get('censored'):
            old=source(p,i,role)
            if n>=len(old['points'])or any(digest_json(q[a])!=digest_json(old['points'][n][a])for a in ('actions','events','placements','counted_times','terminal')):
                raise ValueError('Original complete source parity failed')
        _write(f,z)
    if parity and(z['returns']!=source(p,i,role)['returns']or not z['complete']):raise ValueError('Original whole score changed')
    print('TT591',i,c['id'],j,role,'parity'if parity else'future',z['returns'],z.get('opening_audit',{}).get('pass_all'),flush=True)
    return z


def play(core,shard):
    p=check();os.sched_setaffinity(0,{core});S.C.worker([core]);basis=O.M.MotorBasis(O.M.setup());theta=_read(O.T.FINAL)['theta']
    cpu,wall=process_time(),perf_counter()
    # The strongest compact/lateral old source checks precede any new future.
    for role in ROLES:stream(p,shard,0,role,basis,theta,parity=True)
    for i in range(shard,12,2):
        for j in range(3):
            order=ROLES[(i+j)%2:]+ROLES[:(i+j)%2]
            for role in order:stream(p,i,j,role,basis,theta)
    _write(ROOT/f'clock-{shard}.json',dict(cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,core=core))


def report():
    p=check();parents=[];allrows={r:[]for r in ROLES};complete=True
    for c in p['parents']:
        rows=[];i=c['index']
        for j in range(3):
            row=dict(alternate=j,seed=c['futures'][j]['seed'],roles={})
            for role in ROLES:
                f=path(i,j,role)
                if not f.exists():complete=False;continue
                z=_read(f);allrows[role].append(z);first=z['points'][c['first_playable_point']]
                offers=rally_outcomes(first['events']);future=offers[1:]
                row['roles'][role]=dict(score=z['returns'],complete=z['complete'],censored=z.get('censored',False),
                    original=c['original'][role],source=str(f),sha256=_hash(f),opening=z.get('opening_audit'),
                    first_point_returns=len(first['counted_times']),future_paid=sum(r['legal']for r in future),
                    future_answered=sum(r['powered']for r in future),first_next_paid=None if not future else future[0]['legal'],
                    no_future_offer=not future,points=len(z['points']),controls=sum(len(q['actions'])for q in z['points']),
                    request_checks=sum(q['request_audit']['n']for q in z['points']))
                if not z['complete']:complete=False
            rows.append(row)
        per={}
        for role in ROLES:
            rr=[q['roles'][role]for q in rows if role in q['roles']];v=[q['score']for q in rr if q['complete']]
            per[role]=dict(scores=v,median=median(v)if v else None,total=sum(v),zeros=v.count(0),
                at_least_original=sum(a>=c['original'][role]for a in v),
                at_least_stock_original=sum(a>=c['original']['stock']for a in v),
                matched_opening=sum(q['opening']['pass_all']for q in rr),
                first_next_paid=sum(q['first_next_paid']is True for q in rr))
        parents.append(dict(index=i,id=c['id'],width=c['width'],original=c['original'],rows=rows,summary=per))
    summary={}
    for role,rr in allrows.items():
        v=[z['returns']for z in rr if z['complete']]
        summary[role]=dict(n=len(v),scores=v,total=sum(v),median=median(v)if v else None,zeros=v.count(0),
            reaches={k:sum(a>=k for a in v)for k in (5,10,19,30,36,53,100)},
            censors=sum(z.get('censored',False)for z in rr),
            paid=sum(r['legal']for z in rr for q in z['points']for r in rally_outcomes(q['events'])),
            powered=sum(r['powered']for z in rr for q in z['points']for r in rally_outcomes(q['events'])))
    exceptions=[dict(id=c['id'],alternate=q['alternate'],role=r,checks=z['opening']['checks'])for c in parents for q in c['rows']for r,z in q['roles'].items()if not z['opening']['pass_all']]
    out=dict(protocol=_hash(PLAN),complete=complete,parents=parents,summary=summary,opening_exceptions=exceptions,
        costs={f.name:_read(f)for f in ROOT.glob('clock-*.json')},
        interpretation='Known old12 conditional continuation experiment. Parent-level source scores intentionally strong; three futures per parent are not independent fresh starts. Exact old-history retention remains a separate unchanged criterion.')
    _write(ROOT/'results.json',out);print('TT591 report',complete,summary,'opening exceptions',len(exceptions),flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play','report'));a.add_argument('--core',type=int,default=0);a.add_argument('--shard',type=int,default=0);q=a.parse_args()
    if q.task=='play':play(q.core,q.shard)
    elif q.task=='report':report()
    else:seal();print(_hash(PLAN),flush=True)
