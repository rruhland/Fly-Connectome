"""Verify no-op rollback, exact actual arrivals and complete TT284 whole points."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt284_protected_backup as test, tt37_joint_report as replay
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import paired_delta

OUT=test.ROOT/'results.json'


def paired(a,b):
    if a['cards']!=b['cards'] or len(a['rows'])!=len(b['rows']) or len(a['rows'])!=len(a['cards']):
        raise ValueError('Trial pairs are incomplete')
    rows=[]
    for c,x,y in zip(a['cards'],a['rows'],b['rows'],strict=True):
        tries=y['tt284']['tries']; active=[q for q in tries if q['accepted']]
        fork=test.BASE.first_diff(x,y)
        if not active and not test.BASE.exact_controls(x,y):
            raise ValueError(f'Always-rejected fallback changed issued behavior on {c["id"]}')
        if fork is not None and (not active or fork<active[0]['tick']):
            raise ValueError(f'Path fork precedes its first accepted candidate on {c["id"]}')
        offers=[r['placements']['delivered'] for r in (x,y)]
        old={test.BASE.validator.fingerprint(o):o for o in offers[0]}
        common=[]
        for u in offers[1]:
            k=test.BASE.validator.fingerprint(u)
            v=old.get(k)
            if v is None:
                continue
            common.append(dict(id=c['id'],leg=[v['leg'],u['leg']],sector=[v['selected_sector'],u['selected_sector']],
                               opening=v['leg']==u['leg']==0,touch=[bool(o['near_contact']) for o in (v,u)],
                               paid=[o['near_landed'] for o in (v,u)], fingerprint=k))
        rows.append(dict(id=c['id'],near=[r['score']['learner'] for r in (x,y)],far=[r['score']['opponent'] for r in (x,y)],
                         at_first_different_command=fork,first_accept=active[0]['tick'] if active else None,
                         matches=common, no_first_ball=[not bool(o) for o in offers],
                         actual_accepts=active, actual_attempts=tries, cpu_backup=y['tt284']['backup_cpu_s']))
    return rows


def stats(doc):
    rows=doc['rows']; own=[r['score']['learner'] for r in rows]; far=[r['score']['opponent'] for r in rows]
    attempts=[q for r in rows for q in r['tt284']['tries']]
    cpu=sum(r['tt284']['backup_cpu_s'] for r in rows); total_cpu=sum(r['runtime_cpu_s'] for r in rows)
    eligible=sum(r['tt284']['eligible_snapshots'] for r in rows)
    extra=[v['cpu_s'] for v in attempts]
    offers=Counter(o['selected_sector'] for r in rows for o in r['placements']['delivered'])
    pay=Counter(o['selected_sector'] for r in rows for o in r['placements']['delivered'] if o['near_landed'])
    deliveries,missing=Counter(),[]
    for r in rows:
        req=r['placements']['requested']
        legal_opportunities={o['leg'] for o in r['placements']['delivered']}
        for j,w in enumerate(req):
            end=req[j+1]['time_s'] if j+1<len(req) else float('inf')
            fed=any(e['kind']=='legal_return' and e['side']==1 and w['time_s']<=e['time']<end for e in r['events'])
            deliveries['requests']+=1
            deliveries['legally_fed']+=int(fed)
            deliveries['actual_delivered']+=int(j in legal_opportunities)
            deliveries['failures_after_legal_feed']+=int(fed and j not in legal_opportunities)
            if j not in legal_opportunities:
                missing.append(dict(id=r['shot']['id'],leg=j,legal_feed=fed,selected=w['selected_sector'],
                                    endpoint=r['events'][-1]['kind'],reason=r['events'][-1].get('reason')))
    return dict(scores=own,far=far,total=sum(own),median=float(np.median(own)),zero=own.count(0),
                at_least={str(p):sum(x>=p for x in own) for p in (5,15,30,100)}, best=max(own),
                no_open=sum(not r['placements']['delivered'] for r in rows),offered_by_actual_sector=dict(offers),
                nominal_zero_searches=sum(z.get('legal_trials')==0 for r in rows for z in r['searches']),
                paid_by_actual_sector=dict(pay), searched=sum(r['tt284']['searches'] for r in rows),
                eligible_snapshots=eligible,backup_attempts=len(attempts),backup_accepts=sum(q['accepted'] for q in attempts),
                stopped_by_budget=sum(q['stopped'] for q in attempts),
                backup_candidates=sum(q['extra_candidates'] for q in attempts),
                backup_cpu_s=cpu,backup_wall_s=sum(r['tt284']['backup_wall_s'] for r in rows),
                backup_cpu_quantiles=[float(np.quantile(extra,p)) for p in (0,.5,.9,1)] if attempts else [],
                total_cpu_s=total_cpu,compute_share=cpu/total_cpu,
                far_delivery_accounting=dict(deliveries), no_legal_deliveries=missing,
                actual_play_s=sum(r['tt243']['native_game_s'] for r in rows))


def later_paid(pre,pairs):
    out=[]
    for r,d in zip(pre['rows'],pairs,strict=True):
        observed={a['fingerprint']:a for a in d['matches']}
        for o in r['placements']['delivered']:
            if not o['near_landed'] or not o['receive_line'] or abs(o['receive_line']['xyz'][0])<.265:
                continue
            start=o['far_contact']['time']; end=o['near_contact']['time'];
            local=[x for x in r['searches'] if start<x['tick']/60<=end]
            if not local or local[0]['legal_trials']!=0 or not any(n['legal_trials'] for n in local[1:]):
                continue
            key=test.BASE.validator.fingerprint(o)
            out.append(dict(id=d['id'],leg=o['leg'],initial_zero_tick=local[0]['tick'],same_arrival=observed.get(key),
                            first_later_legal_tick=next(n['tick'] for n in local[1:] if n['legal_trials']),
                            backup_looked_up_on_leg=any(q['epoch']==o['leg']+1 for q in d['actual_attempts']),
                            backup_accepted_on_leg=any(q['epoch']==o['leg']+1 for q in d['actual_accepts'])))
    return out


def run():
    p=test.checked()
    probes={}
    for deck in ('source','protection','held'):
        l=test.ROOT/f'{deck}-before.json.gz'; r=test.ROOT/f'{deck}-after.json.gz'
        if not (l.exists() and r.exists()):
            continue
        a,b=map(_read,(l,r))
        if any(len(d['rows'])!=len(d['cards']) for d in (a,b)):
            continue
        ps=paired(a,b); d=[b-a for a,b in (r['near'] for r in ps)]
        cross=Counter(f"{int(z['paid'][0])}_to_{int(z['paid'][1])}" for q in ps for z in q['matches'])
        opening=Counter(f"{int(z['paid'][0])}_to_{int(z['paid'][1])}" for q in ps for z in q['matches'] if z['opening'])
        probes[deck]=dict(before=stats(a),after=stats(b),pairs=ps,match_pay=dict(cross),exact_opening_pay=dict(opening),
                          whole_point=paired_delta(d),deltas=d,
                          excluding_best_gain=sum(d)-max(0,max(d)),
                          later_paid_exact_wing_guards=later_paid(a,ps) if deck!='source' else [])
    _write(OUT,dict(protocol=_hash(test.PLAN),analysis_sha256=_hash(Path(__file__)),decks=probes))
    print('TT284', {k:(v['before']['scores'],v['after']['scores'],v['whole_point'],v['match_pay']) for k,v in probes.items()},flush=True)


def verify():
    p=_read(OUT)
    if p['protocol']!=_hash(test.PLAN) or 'held' not in p['decks']:
        raise ValueError('Independent held study incomplete')
    d=p['decks']['held']
    gained=[(r,next((v for v in r['matches'] if v['paid']==[False,True]),None)) for r in d['pairs']]
    gained=[(r,v) for r,v in gained if v and r['at_first_different_command'] is not None]
    if not gained:
        return
    r,v=gained[0]
    proof=[]
    for mode in ('before','after'):
        a=_read(test.ROOT/f'held-{mode}.json.gz')
        j=next(k for k,c in enumerate(a['cards']) if c['id']==r['id'])
        c=a['cards'][j]; row=a['rows'][j]
        with patch.object(replay,'arena',test.wide.arena):
            q=replay.replay_case(a['ready'],'random',c,row)
        if q['event_sha256']!=row['tt243']['event_sha256'] or q['clearance']['penetration_samples']:
            raise ValueError('Matched held payoff failed independent native replay')
        proof.append(dict(role=mode,**q))
    _write(test.ROOT/'held-independent-native.json',dict(protocol=_hash(test.PLAN),reason='First held identical changed payment',
                                                       arrival=v,proofs=proof))


if __name__=='__main__':
    import sys
    verify() if sys.argv[-1]=='verify' else run()
