"""One actual post-opening movement per point, learned from public outcomes online."""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt592_continuation_policy as B, tt590_continuation_course as Q
from . import tt588_earn_once as E, tt584_population_course as T
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=B.ROOT;PLAN=ROOT/'protocol.json';REPORT=ROOT/'results.json'
BANK=ROOT/'public-expert-bank.json'
N=72;LAST=24
MODES=('carry','reset','frozen')


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    b=B.prep()
    xy=_read(B.OPTICS)
    b['effect_reference']=dict(center=xy['center'],precision=np.linalg.inv(xy['covariance']).tolist())
    b['source_rule']='A direction is retained exactly when at least one materially enacted post-opening TT590 physical credit observation paid and outperformed its exact continuing control. Distinct directions are not averaged.'
    _write(BANK,b)
    with patch.multiple(T.R,ROOT=ROOT,NEW={'live':N},SEED=B.SEED):
        d,scan=T.R.fresh_decks()
    controls=E.check()['prior']['retention']
    r=np.random.default_rng(B.SEED+1)
    tickets=[[[bool(r.random()<(.44 if i<N-LAST else .32)),float(r.random())]for j in range(18)]for i in range(N)]
    files=[Path(__file__),Path(B.__file__),BANK,B.OPTICS,Q.PLAN,Q.RESULT,E.PLAN,T.PLAN,
           *(Path(f)for f in b['law_sources'])]
    p=dict(schema='tt592-actual-online-public-continuation-v1',deck=d['live'],old=controls,tickets=tickets,
        final_indices=list(range(N-LAST,N)),seed=B.SEED,checked_registry_inputs=scan,
        mechanism='Initially identical actual outcome/field memory. Stock opens every streak. One camera-confirmed post-award approach per native point can receive one exact signed joint feedback field with its original learned geometry and amplitude. Field releases on publicly observed outward flight or official award. No other action trials are made. Official legal return/point-fault outcomes and visible outgoing flight update an action-specific local memory at point end. The carried learner remembers across streaks. Reset sees exactly the same preassigned exploration ticket and candidate order, and forgets all new feedback on each new streak. Frozen never learns or explores. Original TT553 is also played on the closing 24 as reference.',
        audit='Choose no correction on unsupported contexts. No near simulator, native contact, ball state labels, width/ID/seed/trial index features or past stroke playback. Public events include no-feed support and positive winner credit. Study factual later-visit matched opening actions, changed no-exploration decisions, score totals, median survival, and older retention on actual whole streaks. Active learning continues through the independently assigned closing24. All assigned no-op/failed/unoffered cases retained.',
        pins={str(f):_hash(f)for f in files})
    _write(PLAN,p)
    return p


def check():
    p=_read(PLAN)
    if any(_hash(Path(f))!=h for f,h in p['pins'].items()):
        raise ValueError('Changed sealed TT592 actor, roster or factual trained direction')
    return p


def output(stage,i,role):
    return ROOT/f'{stage}-{i:02d}-{role}.json.gz'


def memories(z,stream):
    a=[]
    for p in z['points']:
        if p['settled']is not None:
            a.append(dict(p['settled'],stream=stream))
    return a


def run_streak(p,b,stage,i,role,initial):
    if stage=='old':
        c=p['old'][i];deck,k=E.context(_read(E.PLAN),'retention',c)
    else:deck,k=p['deck'],i
    f=output(stage,i,role)
    digest=dict(protocol=_hash(PLAN),role=role,stage=stage,index=i,starts=digest_json(initial))
    d=_read(f)if f.exists()else dict(**digest,points=[],returns=0,complete=False)
    if any(d[k0]!=v for k0,v in digest.items()):
        raise ValueError('Continuing TT592 learner from unrelated memory or schedule')
    E.verify(d,deck,k)
    book=B.Memory(b,initial,blind=role=='stock')
    updating=stage=='live'and role in ('carry','reset')
    if updating:book.live.extend(memories(d,i))
    tickets=p['tickets'][i]if stage=='live'and role in ('carry','reset')else [[False,0.]]*18
    at=perf_counter()
    while not(d['complete']or d.get('native_censored')):
        n=len(d['points'])
        q,shot=B.S.match.serve(deck,k,n)
        actual=B.point(q,shot,n,d['returns'],book,tickets,sum(p['visit']is not None for p in d['points']))
        d['points'].append(actual);d['complete']=actual['reason']=='arm_fault'
        if actual['reason']=='timeout':
            d['native_censored']=True;d['returns']+=len(actual['counted_times'])
        else:d['returns']=actual['closing_count']
        if updating and actual['settled']is not None:book.live.append(dict(actual['settled'],stream=i))
        E.verify(d,deck,k);_write(f,d)
    v=[q['settled']for q in d['points']if q['settled']is not None]
    print('TT592',stage,i,role,d['returns'],'receipts',[(q['arm'],q['choice']['explore'],q['legal'],q['physical_rms'])for q in v],
          'carried',len(book.live),'wall',round(perf_counter()-at,3),flush=True)
    return d,book.live


def play(role,core,shard=0,parts=1):
    p=seal();b=_read(BANK);B.S.C.worker([core]);memory=[]
    if role=='carry'and parts!=1:raise ValueError('Carried stream is chronological, not shardable')
    indices=range(N-LAST,N)if role=='stock'else range(N)
    for i in indices:
        if i%parts!=shard:continue
        d,m=run_streak(p,b,'live',i,role,memory if role=='carry'else [])
        if role=='carry':
            memory=m
            if (i+1)%12==0:_write(ROOT/f'after-{i+1:02d}.json',dict(protocol=_hash(PLAN),live=memory))
    if role=='carry':_write(ROOT/'final-live.json',dict(protocol=_hash(PLAN),live=memory))


def retention(role,core,shard=0,parts=1):
    p=check();b=_read(BANK);B.S.C.worker([core])
    memory=_read(ROOT/'final-live.json')['live']if role=='carry'else []
    for i in range(len(p['old'])):
        if i%parts==shard:run_streak(p,b,'old',i,role,memory)


def first_act(z):
    for j,q in enumerate(z['points']):
        if q['visit']is not None:return j,q,q['visit']
    return None


def match_decisions(p,b,data,i,memory):
    a=first_act(data['carry'])
    if a is None:return []
    j,q,x=a
    out=[]
    for role in ('reset','frozen','stock'):
        if role not in data:continue
        v=first_act(data[role])
        if v is None:continue
        k,z,y=v
        same_point=j==k and all(q[k0]==z[k0]for k0 in ('card','shot','opening_count'))
        same_controls=same_point and x['t']==y['t'] and q['actions'][:x['t']]==z['actions'][:y['t']]
        if not same_controls or x['public']!=y['public']:continue
        if j and any(digest_json([v['events']for v in data['carry']['points'][:j]])!=
                     digest_json([v['events']for v in data[role]['points'][:j]])for t in (0,)):
            continue
        if x['arm']==y['arm']or x['legal'] is not True or y['legal']is not False or x['choice']['explore'] or x['arm']==B.ZERO:
            continue
        fresh,ref=B.Memory(b).choose(np.asarray(x['public']),False,0.)
        nofail,_=B.Memory(b,[w for w in memory if w['legal']]).choose(np.asarray(x['public']),False,0.)
        actual,_=B.Memory(b,memory).choose(np.asarray(x['public']),False,0.)
        if actual!=x['arm']:raise ValueError('Recorded causal carried choice not reconstructed')
        out.append(dict(i=i,id=q['card']['id'],point=j,control=role,fields=[y['arm'],x['arm']],
             exact_prefix=True,actual_current=[y['legal'],x['legal']],whole=[data[role]['returns'],data['carry']['returns']],
             scored_after=[y['next_legal'],x['next_legal']],did_prior_experience_change=fresh!=actual,
             actual_prior_misses_needed=nofail!=actual,arch_default=fresh,carried_without_misses=nofail,
             occurred_under_exploration=x['choice']['explore'],source_actions=[y['choice'],x['choice']]))
    return out


def describe(data):
    a=[T.summarize(v)for v in data]
    out=dict(returns=[q['score']for q in a],complete=sum(q['complete']for q in a),old_stock_acts=sum(q['opening']is True for q in a),
             powered=sum(q['powered']for q in a),real_offers=sum(q['offers']for q in a),no_feeds=sum(q['no_feeds']for q in a),
             total=sum(q['score']for q in a),median=float(np.median([q['score']for q in a])),
             zeros=sum(q['score']==0 for q in a),over5=sum(q['score']>=5 for q in a),over10=sum(q['score']>=10 for q in a),
             over30=sum(q['score']>=30 for q in a))
    v=[q['settled']for z in data for q in z['points']if q['settled']is not None and 'settled'in q] if data and 'settled'in data[0]['points'][0]else []
    out.update(acted=dict(Counter(q['arm']for q in v)),public_paid=sum(q['legal']for q in v),
               visits=len(v),public_flight=sum(q['optical_quality']is not None for q in v),
               explored=sum(q['choice']['explore']for q in v),point_cpu_s=sum(q['cpu']for q in a))
    return out


def report():
    p=check();b=_read(BANK)
    game={};causal=[];memory=[];allroles={}
    for i in range(N):
        rolelist=(*MODES,'stock')if i>=N-LAST else MODES
        data={r:_read(output('live',i,r))for r in rolelist}
        causal.extend(match_decisions(p,b,data,i,memory))
        memory.extend(memories(data['carry'],i))
        game[i]=data
    if digest_json(memory)!=digest_json(_read(ROOT/'final-live.json')['live']):
        raise ValueError('Full chronological public replay did not reconstruct carried checkpoint')
    for tag,idx in [('all',list(range(N))),('closing',list(range(N-LAST,N))),*((f'bin-{j:02}',list(range(j,j+12)))for j in range(0,N,12))]:
        roles=(*MODES,'stock')if idx[0]>=N-LAST else MODES
        allroles[tag]={r:describe([game[i][r]for i in idx])for r in roles}
    old={}
    for r in ('stock','carry','frozen'):
        old[r]=describe([_read(Path(c['stocks']['tape']))if r=='stock'else _read(output('old',i,r))for i,c in enumerate(p['old'])])
    z=dict(protocol=_hash(PLAN),policy=_hash(BANK),phases=allroles,old=old,
           matched_new_payoffs_without_exploration=causal,endpoint=_hash(ROOT/'final-live.json'))
    _write(REPORT,z)
    print('TT592 all actual online comparison',allroles['closing'],old,causal,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('task',choices=('seal','play','old','report'))
    p.add_argument('--role',default='carry',choices=(*MODES,'stock'))
    p.add_argument('--core',type=int,default=3);p.add_argument('--shard',type=int,default=0)
    p.add_argument('--parts',type=int,default=1);a=p.parse_args()
    if a.task=='seal':
        q=seal();print('TT592 sealed',_hash(PLAN),len(_read(BANK)['choices']),len(q['deck']['assessment']),flush=True)
    elif a.task=='play':play(a.role,a.core,a.shard,a.parts)
    elif a.task=='old':retention(a.role,a.core,a.shard,a.parts)
    else:report()
