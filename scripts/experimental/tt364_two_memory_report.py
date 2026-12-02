"""Score TT364 native full points without assigning different later balls the same ID."""
from collections import Counter
from pathlib import Path

from . import tt356_surprise_report as physical, tt364_two_memories as k
from .tt4_transfer_trial import _hash, _read, _write


def selector(rows):
    results=[]; total=Counter(); all_attempts=[]
    for r in rows:
        l=r['tt364']; actual=[a for a in l['attempts'] if a['accept']]
        for a in actual:
            if a['stopped'] or not(a['primary']['robust']<2 and a['ordinary']['robust']==2
                                   and a['ordinary']['score']<a['primary']['score']):
                raise ValueError('Issued a speculative plan that did not beat the fixed public test')
        q=dict(id=r['shot']['id'],stock_searches=l['total_searches'],snapshots=l['snapshots'],
               attempts=len(l['attempts']),adopted=len(actual),guards_stopped=sum(x['stopped'] for x in l['attempts']),
               extra_candidates=sum(a['extra_candidates'] for a in l['attempts']),overhead_cpu_s=l['overhead_cpu_s'],
               overhead_wall_s=l['overhead_wall_s'])
        total.update({x:y for x,y in q.items() if x!='id'});results.append(q)
        all_attempts.extend(dict(id=q['id'],**a) for a in l['attempts'])
    return dict(totals=dict(total),by_release=results,attempts=all_attempts)


def known_action_identity(p,summary):
    evidence=_read(k.EVIDENCE)
    out=[]
    for case in summary['rows']:
        if case['role'] not in ('high_fifo_rescue','ordinary_fifo_rescue'):
            continue
        y=case['refs']['combined']; observed=Path(y['tape'])
        if _hash(observed)!=y['sha256']:
            raise ValueError('Known issued action tape changed')
        now=_read(observed)['rows'][0]
        if case['role']=='ordinary_fifo_rescue':
            prior=next(q for q in evidence['rows'] if q['id']==case['id'] and q['role']=='ordinary_practice_fifo')
            filepath,old=prior['source_actions']; filepath=Path(filepath)
            if _hash(filepath)!=old:
                raise ValueError('Established actual acquisition tape changed')
        else:
            filepath=k.exact.ROOT/f"{case['id']}-from-{case['prefix']}.json.gz"
            old=p['pins'][str(filepath)]
        reference=_read(filepath)['rows'][0]
        n=min(len(now['actions']),len(reference['actions']))
        x=physical.first_diff(now,reference)
        same_events=now['events']==reference['events'][:len(now['events'])]
        out.append(dict(id=case['id'],leg=case['leg'],prior=str(filepath),expected_sha256=old,
                        compared_controls=n,actual_signed_prefix_equal=x in (None,n),
                        earliest_different_control=x,all_current_native_events_equal=same_events,
                        prior_return=k.exact.info(reference,case['leg']),current_return=k.exact.info(now,case['leg'])))
    return out


def report():
    p=k.seal(); known=_read(k.ROOT/'known.json')
    if not known['complete'] or known['protocol_sha256']!=_hash(k.PLAN):
        raise ValueError('Exact complementary diagnostics are not complete')
    witness=known_action_identity(p,known)
    out=dict(protocol_sha256=_hash(k.PLAN),details_known=known,previously_acquired_action_identity=witness)
    roles=('high','ordinary','combined')
    if not known['passes']:
        if any((k.ROOT/f'held-{r}.json.gz').exists() for r in roles):
            raise ValueError('Do not open new launches after failed mechanism test')
        out['held_status']='closed under predeclared gate'
        _write(k.ROOT/'results.json',out)
        return out
    cards=p['held']['assessment'];archives={};expo={};files={}
    for role in roles:
        file=k.ROOT/f'held-{role}.json.gz'; base=k.ORDINARY if role=='ordinary' else k.HIGH
        d=physical.complete(file,cards,base)
        if d['mode']!='frozen' or d['plan_sha256']!=_hash(k.ROOT/'held-plan.json') or d['cap']!=p['held']['cap']:
            raise ValueError('A full held policy ran at another dose or on different cards')
        wanted=_read(base)['rows'][-1]['memory']['after']
        if any(r['tt364']['role']!=role or r['tt364']['archive_checked'] or r['tt364']['known_activation'] is not None
               or r['memory']!={'before':wanted,'after':wanted} or r['planner'].get('credited_fragments',0) for r in d['rows']):
            raise ValueError('Full held exercise used known-case switching or wrote to a bank')
        archives[role]=d
        expo[role]=physical.exposure([physical.receipts(c,r,'ordinary') for c,r in zip(cards,d['rows'],strict=True)])
        files[role]=dict(raw_tape=str(file),data_sha256=_hash(file),bank_sha256=_hash(k.G.weights(file)))
    pairs={role:physical.pair(archives[role],archives['combined'],expo[role],expo['combined'])
           for role in ('high','ordinary')}
    control=selector(archives['combined']['rows']);combo=expo['combined']
    decision=dict(median_preserved=combo['median']>=max(expo[s]['median'] for s in ('high','ordinary')),
                  count_at_least_five_preserved=combo['five_or_more']>=max(expo[s]['five_or_more'] for s in ('high','ordinary')),
                  novel_exact_new_paid_and_answered=bool(any(pairs[s]['strong_gain'] for s in pairs)),
                  no_exact_paid_and_answered_lost=not any(pairs[s]['exact_loss'] for s in pairs),
                  shadow_cpu_below_half_unchanged_high_cpu=(control['totals']['overhead_cpu_s']<=.5*expo['high']['cpu_s']))
    a=pairs['high']['strong_gain'];b=pairs['ordinary']['strong_gain']
    key=lambda q:(q['id'],q['leg'],q['incoming_sha256'])
    recovery=dict(added_over_incumbent_on_identical_receive=a, gained_over_pure_ordinary=b,
                  answered_where_both_pure_roles_missed=[q for q in a if key(q) in {key(x) for x in b}])
    out.update(held_status='complete',held=expo,held_associations=pairs,held_input_tapes=files,selector=control,
               attribution=recovery,
               held_gate=dict(passed=all(decision.values()),requirements=decision))
    _write(k.ROOT/'results.json',out)
    for role,v in expo.items():print(role,v['own'],v['far'],v['median'],v['five_or_more'],v['endings'])
    print('held gate',out['held_gate'],'search costs',control['totals'])
    return out


if __name__=='__main__':report()
