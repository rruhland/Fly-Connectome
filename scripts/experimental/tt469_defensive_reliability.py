"""Prospective complete-game comparison of TT463 and TT467 on new measured serves."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time

import numpy as np

from . import tt462_streak_match as match, tt462_streak_witness as witness
from . import tt464_opponent_reliability as scoring, tt463_reactive_repair as old
from . import tt467_defensive_reply as new, tt467_archive_test as commissioning
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

ROOT=Path('artifacts/tt469_defensive_reliability');PLAN=ROOT/'protocol.json';ROLES=('tt463','tt467')
SEED=4691203
BLOCKS=(256,128,128);MINIMUM=400;THRESHOLD=.99
T464=ROOT.parent/'tt464_opponent_reliability';TAPES=ROOT/'complete-native.json.gz'


@lru_cache(maxsize=1)
def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Presealed court, model or recorded provenance changed')
        return p
    if not _read(commissioning.ROOT/'results.json')['possible_held_advance']:
        raise ValueError('No verified matched physical benefit or failed preservation guard')
    motor=match.motor;pool,raw=match.measured();_,_,seeds,used,limits,_=pool.reference.candidate_pool()
    allplans=set(motor.G.manifests(before=469)); prior=(T464/'protocol.json',T464/'reserve'/'protocol.json')
    allplans.update(prior)
    for d in ROOT.parent.glob('tt4[3456][0-9]_*'):
        if d==ROOT:continue
        for f in ('*plan.json','*starts.json','**/protocol.json','streak-*.json.gz','witness.json.gz'):
            allplans.update(d.glob(f))
    for p in sorted(allplans):
        for row in motor.G.fresh.records(_read(p)):
            i=row.get('id',row.get('release'))
            if isinstance(i,int):used.add(i)
            seeds.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    def ph(i):return digest_json({k:v for k,v in pool.rotate(raw[i]).items() if k!='id'})
    seen={ph(i) for i in used if i in raw};rng=np.random.default_rng(SEED);candidates=sorted(pool.eligible(raw,used,limits));rng.shuffle(candidates)
    def rs():
        while (n:=int(rng.integers(1,2**30))) in seeds:pass
        seeds.add(n);return n
    cards=[];limit=sum(BLOCKS)
    for i in candidates:
        k=ph(i)
        if k in seen:continue
        seen.add(k);j=len(cards);card=dict(pool.card(i,'full',j,rs()),index=j,opening='random',profile='reach',
                              exposure=('compact','lateral')[j%2],reply_seed=rs())
        cards.append(card)
        if len(cards)==limit:break
    if len(cards)!=limit:raise ValueError('Not enough actual independently measured starts available')
    assert not {u['id'] for u in cards}&{c['id'] for f in prior for c in _read(f)['assessment']}
    pins=(Path(__file__),Path(old.__file__),Path(new.__file__),Path(match.__file__),Path(scoring.__file__),Path(witness.__file__),
          Path(motor.__file__),Path(motor.C.core.__file__),motor.C.core.ATLAS,motor.G.FEEDS,match.checkpoint('carried'),
          commissioning.PLAN,commissioning.ROOT/'results.json',*prior)
    p=dict(schema='tt469-fully-independent-defensive-reliability',pins={str(f):_hash(f) for f in pins},
           minimum_arm_returns=MINIMUM,threshold=THRESHOLD,block_sizes=BLOCKS,
           assessment=cards,shots={str(c['id']):pool.rotate(raw[c['id']]) for c in cards},
           design='Both roles play every assigned real complete point with the same frozen trained near learner, native physics, '
                  'standard compact/wider variation and future per-leg random placement streams. TT467 makes one defensive attempt '
                  'only after normal TT463 rejects a contactable candidate. Play 256 balanced fresh points, then all of the next '
                  'preassigned 128-point block in both roles only if either measured denominator is below 400; use the final '
                  '128 if still necessary. The decision uses denominator only, never observed rate or comparative outcomes.',
           denominator='An actual legal near-arm contact followed by a real far table bounce is one legal return even if it wins '
                       'outright. The measured initial serve is unearned, and missed legal launch deliveries and no legal opening '
                       'feed are recorded distinctly. Conditional far success requires the ensuing actual powered far stroke and '
                       'native legal near landing. Keep every point and report actual variation, plus matched exact shared recoveries.',
           scope='No TT464 primary/reserve release, measured fingerprint or seed is reused. This separate comparison never '
                 'reads their outcomes. Match paid prior controls, reveal validation only after freezing the engineering trial.')
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p)
    print('TT469 preassigned',len(cards), 'whole-point block sizes',BLOCKS, 'cohort_sha',_hash(PLAN),flush=True)
    return p


def point_job(args):
    c,shot,plan_hash=args;t=process_time();role_rows={}
    for role in ROLES:
        log=[];solver=old if role=='tt463' else new
        with solver.enabled(log):point=match.play_one(match.motor.WORLD[0],c,shot,'carried',0)
        offers=rally_outcomes(point['events']);legal=sum(r['legal'] for r in offers);answered=sum(r['powered'] for r in offers)
        if sum(r['won_on_return'] for r in offers)!=legal-answered or point['offers']!=len(offers) or point['closing_count']!=legal:
            raise ValueError('An actual unreturned legal landing or a no-feed was incorrectly credited')
        deliveries=point['placements']['delivered'];initial=any(e['kind']=='legal_return' and e['side']==1 for e in point['events'])
        if len(deliveries)!=len(offers):raise ValueError('An apparent opponent answer was not the actual powered reply')
        role_rows[role]=dict(id=c['id'],exposure=c['exposure'],legal=legal,answered=answered,no_feed=not offers,
                             initial_legal_feed=initial,physical_deliveries=len(deliveries),interventions=log,point=point)
    z=dict(plan_sha256=plan_hash,index=c['index'],id=c['id'],roles=role_rows,cpu_s=process_time()-t)
    _write(ROOT/'runs'/f'{c["index"]:03d}.json.gz',z)
    return c['index'],c['id'],[(role,role_rows[role]['legal'],role_rows[role]['answered']) for role in ROLES]


def completed(n,p):
    rows=[]
    for c in p['assessment'][:n]:
        f=ROOT/'runs'/f'{c["index"]:03d}.json.gz'
        if not f.exists():continue
        x=_read(f)
        if x['plan_sha256']!=_hash(PLAN) or x['id']!=c['id'] or x['index']!=c['index']:
            raise ValueError('Unexpected completed physical pair')
        rows.append(x)
    return rows


def current_score(rows):return {u:sum(r['roles'][u]['legal'] for r in rows) for u in ROLES}


def run(cores):
    p=seal();(ROOT/'runs').mkdir(exist_ok=True);cut=0;cpu0=process_time();plan_hash=_hash(PLAN)
    for j,b in enumerate(BLOCKS):
        cut+=b;have=completed(cut,p);ids={r['id'] for r in have}
        jobs=[(c,p['shots'][str(c['id'])],plan_hash) for c in p['assessment'][:cut] if c['id'] not in ids]
        if jobs:
            with get_context('spawn').Pool(len(cores),initializer=match.motor.worker,initargs=(tuple(cores),)) as w:
                for n,(idx,i,s) in enumerate(w.imap_unordered(point_job,jobs,chunksize=1),len(have)+1):
                    if n%16==0 or n==cut:print('TT469 physical pair',n,'of',cut,'latest start',i,s,flush=True)
        rows=completed(cut,p)
        if len(rows)!=cut:raise ValueError('Incomplete preassigned whole block')
        d=current_score(rows);print('TT469 block',j+1,cut,'real legal-arm denominators',d,flush=True)
        if min(d.values())>=MINIMUM:break
    _write(TAPES,dict(plan_sha256=plan_hash,blocks=j+1,complete_points=cut,rows=rows))
    return report()


def exact_opportunities(a,b):
    z=[]
    def own_receipt(row):
        ev=row['point']['events'];k=[j for j,x in enumerate(ev) if x['kind']=='legal_return' and x['side']==1][1:]
        w=[r for r in rally_outcomes(ev) if r['legal']]
        return [(j,ev[j],v['powered']) for j,v in zip(k,w,strict=True)]
    for P,Q in zip(a,b,strict=True):
        x,y=P['point'],Q['point'];L=own_receipt(P);R=own_receipt(Q)
        for leg,(U,V) in enumerate(zip(L,R)):
            i,u,pa=U;j,v,pb=V
            if u!=v or x['events'][:i+1]!=y['events'][:j+1]:break
            n=int(np.ceil(u['time']/match.motor.MP.DT-1e-7));
            if x['actions'][:n]!=y['actions'][:n]:break
            z.append(dict(id=P['id'],ordinal=leg,legal_bounce=u['ball'],time=u['time'],tt463=pa,tt467=pb,exposure=P['exposure']))
    return z


def report():
    p=seal();data=_read(TAPES);rows=data['rows'];q={u:[r['roles'][u] for r in rows] for u in ROLES}
    if data['plan_sha256']!=_hash(PLAN) or [r['id'] for r in rows]!=[c['id'] for c in p['assessment'][:len(rows)]]:
        raise ValueError('Not all prospectively assigned complete games are present')
    result={}
    for role,a in q.items():
        S=scoring.stats(a);z=Counter();defense=[];misses=[]
        for x in a:
            z['initial_legal_without_far_reply']+=x['no_feed'] and x['initial_legal_feed']
            z['no_legal_initial_feed']+=x['no_feed'] and not x['initial_legal_feed']
            z['far_deliveries']+=x['physical_deliveries'];z['naturally_ended']+=x['point']['terminal']['kind']=='point'
            z['native_own_wins_on_legal_return']+=x['legal']-x['answered']
            defense.extend(dict(id=x['id'],**d) for d in x['interventions'] if d['mode']==new.PROFILE)
            misses.extend(dict(id=x['id'],width=x['exposure'],reason=x['point']['terminal'].get('reason'),
                          ball=[e for e in x['point']['events'] if e['kind']=='legal_return' and e['side']==1][-1],
                          actual_far_plan=x['point']['placements']['requested'][-1]) for _ in range(x['legal']-x['answered']))
        result[role]=dict(all=S,widths={w:scoring.stats([r for r in a if r['exposure']==w]) for w in ('compact','lateral')},
                          flight=scoring.flight_report(a),physical=dict(z),defensive_probes=defense,missed_legal_shots=misses,
                          meets_point_rate_and_volume=bool(S['legal']>=MINIMUM and S['rate']>=THRESHOLD))
    exact=exact_opportunities(*[q[u] for u in ROLES]);wins=[z for z in exact if z['tt467'] and not z['tt463']];lost=[z for z in exact if z['tt463'] and not z['tt467']]
    paired=scoring.paired_games(*[q[u] for u in ROLES]); paired.update(strict_actual_shared=len(exact),strict_new_return=wins,strict_lost_return=lost)
    d=dict(plan=_hash(PLAN),tape=_hash(TAPES),roles=result,paired=paired,complete_point_pairs=len(rows),blocks=data['blocks'],
           physical_cpu_s=sum(r['cpu_s'] for r in rows))
    _write(ROOT/'results.json',d);print('TT469 summary',[(u,q['all']) for u,q in result.items()],
                 'exact newer legal replies',wins,'strict new losses',lost,flush=True);return d


def confirm():
    p=seal();all0=_read(TAPES);d=_read(ROOT/'results.json');wins=d['paired']['strict_new_return'];r=None
    if wins:r=next(z for z in all0['rows'] if z['id']==wins[0]['id'])
    else:r=next((z for z in all0['rows'] if any(a['mode']==new.PROFILE and a['accepted'] for a in z['roles']['tt467']['interventions'])),None)
    if r is None:
        _write(ROOT/'native-first.json',dict(plan=_hash(PLAN),id=None,replays={}));return
    ready=_read(match.motor.T.b.SOURCE)['ready'];replays={}
    with witness.court(ready) as (a,cad):
        for u,s in zip(ROLES,(old,new),strict=True):
            with s.enabled([]):replays[u]=witness.replay_point(a,cad,r['roles'][u]['point'],u)
    _write(ROOT/'native-first.json',dict(plan=_hash(PLAN),id=r['id'],matched_rescue=bool(wins),replays=replays))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('step',choices=('seal','run','report','confirm'))
    p.add_argument('--cores',type=int,nargs='+',default=[0,1,4]);a=p.parse_args()
    if a.step=='run':run(a.cores)
    else:{'seal':seal,'report':report,'confirm':confirm}[a.step]()
