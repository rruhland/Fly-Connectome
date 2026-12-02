"""Compare genuinely online retention, its factual FIFO control, and a frozen anchor."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from . import tt296_online_retention as t, tt294_retention_report as measure
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows


RESULT=t.ROOT/'results.json'
VERIFY=t.ROOT/'fresh-native-witness.json'


def retained(file,initial):
    moves=load_rows(file); records=Counter(); distinct={}
    for v in moves:
        e=v[2]; name=('actual_online' if e[0]=='live' and e[1]>initial else
                      'TT287' if e[0]=='live' and e[1]>t.previous.stamp(t.previous.OLDER) else 'pre_TT287')
        records[name]+=1
        distinct.setdefault(name,set()).add(e)
    return {k:dict(rows=v,distinct_paid_groups=len(distinct[k])) for k,v in records.items()}


def measure_training(p):
    late=_read(t.previous.FIFO)
    ordinary=dict(cards=late['cards'][:t.N_TRAIN],rows=late['rows'][:t.N_TRAIN])
    diverse=_read(t.LIVE)
    if any(x['cards']!=p['practice'] or len(x['rows'])!=p['starts'] for x in (ordinary,diverse)):
        raise ValueError('Same canonical training launches must count in both live histories')
    if _read(t.BR)['tape']!=_hash(t.LIVE):
        raise ValueError('Need the verified naturally attained online checkpoint')
    def account(d,role):
        annotated=[]
        for r in d['rows']:
            wall=(r['tt296']['wall_s'] if role=='coverage' else r['tt243']['wall_s'])
            annotated.append(dict(r,tt287=dict(wall_s=wall)))
        return measure.held_stats(dict(d,rows=annotated))

    s={k:account(d,k) for k,d in (('fifo',ordinary),('coverage',diverse))}
    s['fifo']['retained']=retained(t.FIFO,p['entry_serial'])
    s['coverage']['retained']=retained(t.LIVE,p['entry_serial'])
    visits=[]; offered=accepted=0; elapsed=0.
    for c,r in zip(diverse['cards'],diverse['rows'],strict=True):
        z=r['tt296']
        available=[event for k in z['credits'] for event in k['actual_candidates']]
        admitted=[i for i in available if i['dropped'] is not None]
        offered+=len(available); accepted+=len(admitted); elapsed+=z['extra_retention_cpu_s']
        visits.append(dict(id=c['id'],physical_reward_count=len(z['credits']),offers=len(available),accepted=len(admitted),
                           extra_retention_cpu_s=z['extra_retention_cpu_s'],game_cpu_s=r['runtime_cpu_s']))
    s['fifo']['actual_candidate_writes']=sum(r['planner'].get('credited_fragments',0) for r in ordinary['rows'])
    s['coverage']['actual_paid_capture_count']=offered
    s['coverage']['ever_admitted_online']=accepted
    s['coverage']['rejected_paid_fragments']=offered-accepted
    s['coverage']['overflow_after_successful_admission']=accepted-s['coverage']['retained'].get('actual_online',{}).get('rows',0)
    s['coverage']['extra_retention_cpu_s']=elapsed
    s['coverage']['extra_per_capture_ms']=elapsed/offered*1000. if offered else None
    s['coverage']['admission_by_actual_start']=visits
    fork=t.t.matched_fork(0,ordinary['rows'][0],diverse['rows'][0])
    return dict(roles=s,same_initial_reward_fork=fork,independent_evolving_practice=measure.pair(ordinary,diverse))


def diagnostics(p):
    out={}
    saved_entry={'11352':(t.previous.tt291.ROOT/'before.json.gz',11352),
                 '10756':(t.t.ROOT/'after.json.gz',10756)}
    for x in t.CASES:
        rows={'entry':measure.archived(*saved_entry[str(x)])}
        for role in ('coverage','fifo'):
            rows[role]=measure.archived(t.ROOT/f'probe-{role}.json.gz',x)
        r={k:measure.first_offer(d[1]) for k,d in rows.items()}
        if not all(r.values()) or len({w['actual_arrival'] for w in r.values()})!=1:
            raise ValueError('A fixed diagnostic did not produce the same actual first delivery')
        out[str(x)]=r
    return out


def assay(p):
    roles={}
    for role in p['analysis_roles']:
        path=t.ROOT/f'held-{role}.json.gz';d=_read(path);source=t.FILES[role]
        bank=_read(source)['rows'][-1]['memory']['after']
        if (d['carry_sha256']!=_hash(source) or d['deck']!='assessment' or d['mode']!='frozen'
                or d['cap']!=p['cap'] or d['plan_sha256']!=_hash(t.PLAN) or d['cards']!=p['assessment']
                or len(d['rows'])!=len(d['cards']) or any(
                    r['memory']['before']!=bank or r['memory']['after']!=bank for r in d['rows'])):
            raise ValueError('Fresh sealed assignment not complete with the actual fixed endpoint bank')
        roles[role]=d
    return roles


def report(training=False):
    p=t.checked(); acquired=measure_training(p)
    if training:
        _write(t.ROOT/'training-results.json',dict(protocol=_hash(t.PLAN),train=acquired))
        print('TT296 training', {k:(v['total'],sum(v['far']),v['median']) for k,v in acquired['roles'].items()},flush=True)
        return
    held=assay(p);physical={k:measure.held_stats(d) for k,d in held.items()}
    r=dict(protocol=_hash(t.PLAN),analysis=_hash(Path(__file__)),training=acquired,held=physical,
           comparisons={f'{b}_vs_{a}':measure.pair(held[a],held[b]) for a,b in (('fifo','coverage'),('entry','coverage'),('entry','fifo'))},
           probes=diagnostics(p),sources={k:_hash(t.ROOT/f'held-{k}.json.gz') for k in held})
    _write(RESULT,r)
    print('TT296 held', {k:(v['own'],v['total'],v['median']) for k,v in physical.items()},flush=True)


def verify():
    p=t.checked(); ends=assay(p); r=_read(RESULT)
    if r['protocol']!=_hash(t.PLAN):
        raise ValueError('Exact prospective examination changed')
    pairing=r['comparisons']['coverage_vs_fifo']['per_start']
    good=next((dict(id=g['id'],**w) for g in pairing for w in g['actual_shared'] if w['near_paid']==[False,True]),None)
    receipts={}
    if good:
        for k in ('fifo','coverage'):
            d=ends[k];r=next(x for x in d['rows'] if x['shot']['id']==good['id'])
            got=t.t.fresh.replay_record(k,d,r)
            if got['clearance']['penetration_samples'] or not got['clearance']['samples']:
                raise ValueError('Fresh exact candidate differs in independent physical replay')
            receipts[k]=got
    _write(VERIFY,dict(results=_hash(RESULT),matched=good,cad=receipts))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('training','report','verify'));k=a.parse_args().stage
    verify() if k=='verify' else report(k=='training')
