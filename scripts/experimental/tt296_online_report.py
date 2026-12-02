"""Compare genuinely online retention, its factual FIFO control, and a frozen anchor."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from . import tt296_online_retention as t, tt294_retention_report as measure
from .tt279_wing_diagnosis import response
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


def exact_offline_overlap():
    fingerprint=t.previous.earlier.signature
    stored={fingerprint(r) for r in load_rows(t.previous.FILES['coverage'])}
    lower=t.previous.stamp(t.previous.OLDER); upper=t.previous.stamp(t.SOURCE)
    c=Counter()
    for row in load_rows(t.LIVE):
        if fingerprint(row) not in stored:
            continue
        tag=row[2]
        k=('actual_shared_later' if tag[0]=='live' and tag[1]>upper else
           'TT287' if tag[0]=='live' and tag[1]>lower else 'pre_TT287')
        c[k]+=1
    return dict(exact_row_overlap=sum(c.values()),parts=dict(c),
                scope='Archive signature intersection only. No TT294 endpoint or motion was loaded for online selection.')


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
    return dict(roles=s,same_initial_reward_fork=fork,independent_evolving_practice=measure.pair(ordinary,diverse),
                comparison_with_off_policy_archive=exact_offline_overlap())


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


def changed_paid_departures(first,second,pair):
    """Describe the first matched arrival with two distinct physical legal responses."""
    out=[]
    for a,b,g in zip(first['rows'],second['rows'],pair['per_start'],strict=True):
        streams=[{w['leg']:w for w in r['placements']['delivered']} for r in (a,b)]
        for m in g['actual_shared']:
            if m['near_paid']!=[True,True]:
                continue
            legs=[m['before_leg'],m['after_leg']]
            w=[stream[leg] for stream,leg in zip(streams,legs,strict=True)]
            re=[response(r,s) for r,s in zip((a,b),w,strict=True)]
            if re[0]==re[1]:
                continue
            following=[]
            for r,stream,leg in zip((a,b),streams,legs,strict=True):
                s=stream.get(leg+1)
                following.append(dict(leg=leg+1,sector=s['selected_sector'],receive_line=s['receive_line'],
                                      incoming_sha256=measure.arrival(r['events'],s),
                                      paid=bool(s['near_landed'])) if s is not None else None)
            out.append(dict(**m,id=g['id'],own=g['own'],near_responses=re,
                            following_physical_offers=following,
                            exact_following_offer=all(following) and (
                                following[0]['incoming_sha256']==following[1]['incoming_sha256'])))
            break
    return out


def report(training=False):
    p=t.checked(); acquired=measure_training(p)
    if training:
        _write(t.ROOT/'training-results.json',dict(protocol=_hash(t.PLAN),train=acquired))
        print('TT296 training', {k:(v['total'],sum(v['far']),v['median']) for k,v in acquired['roles'].items()},flush=True)
        return
    held=assay(p);physical={k:measure.held_stats(d) for k,d in held.items()}
    pairs={}
    for a,b in (('fifo','coverage'),('entry','coverage'),('entry','fifo')):
        pair=measure.pair(held[a],held[b]); pairs[f'{b}_vs_{a}']=pair
        pair['first_shared_paid_but_different_native_departure_by_start']=changed_paid_departures(held[a],held[b],pair)
    r=dict(protocol=_hash(t.PLAN),analysis=_hash(Path(__file__)),training=acquired,held=physical,comparisons=pairs,
           probes=diagnostics(p),sources={k:_hash(t.ROOT/f'held-{k}.json.gz') for k in held})
    _write(RESULT,r)
    print('TT296 held', {k:(v['own'],v['total'],v['median']) for k,v in physical.items()},flush=True)


def verify():
    p=t.checked(); ends=assay(p); r=_read(RESULT)
    if r['protocol']!=_hash(t.PLAN):
        raise ValueError('Exact prospective examination changed')
    changed=[]; requested={}
    def book(role,ident,scope):
        requested.setdefault((role,ident),[]).append(scope)
    for base in ('fifo','entry'):
        pair=r['comparisons'][f'coverage_vs_{base}']
        for g in pair['per_start']:
            for w in g['actual_shared']:
                if w['near_paid'][0]==w['near_paid'][1]:
                    continue
                changed.append(dict(control=base,id=g['id'],**w))
                for role in (base,'coverage'):
                    book(role,g['id'],f'exact held payoff change versus {base}')
        if base=='fifo' and not changed:
            # Independently replay the strongest FIFO win with a demonstrated earlier
            # change in two paid responses. The longest coverage win has a separate witness.
            shorter=[v for v in pair['first_shared_paid_but_different_native_departure_by_start']
                     if v['own'][1]<v['own'][0] and all(v['following_physical_offers']) and not v['exact_following_offer']]
            if shorter:
                loss=min(shorter,key=lambda v:v['own'][1]-v['own'][0])
                for role in ('fifo','coverage'):
                    book(role,loss['id'],'Largest shortened point with different legal departures on a shared arrival')
    receipts={}
    for (k,j),scopes in requested.items():
        d=ends[k];row=next(x for x in d['rows'] if x['shot']['id']==j)
        got=t.t.fresh.replay_record(k,d,row)
        if got['clearance']['penetration_samples'] or not got['clearance']['samples']:
            raise ValueError('Fresh comparison differs in independent physical replay')
        # The long event/action tape remains separate from compact receipt scores.
        got['score']={side:got['score'][side] for side in ('learner','opponent')}
        receipts[f'{k}-{j}']=dict(scopes=scopes,native=got)
    _write(VERIFY,dict(results=_hash(RESULT),exact_pay_changes=changed,cad=receipts))


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('training','report','verify'));k=a.parse_args().stage
    verify() if k=='verify' else report(k=='training')
