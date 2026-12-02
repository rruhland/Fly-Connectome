"""Separate full-world retention, exact arrival changes, and the two known probes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import tt294_earned_retention as t
from .tt19_view_full_game import digest_json
from .tt111_course_report import paired_delta
from .tt258_matched_receives import arrival
from .tt290_curriculum_report import box_outer, ordinary_requests, tally_requests
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows

RESULT=t.ROOT/'results.json'
NATIVE=t.ROOT/'native-witnesses.json'
ROLE=tuple(t.FILES)


def archived(file,ident):
    d=_read(file)
    return next((d,r) for c,r in zip(d['cards'],d['rows'],strict=True) if c['id']==ident)


def known():
    core_mid,core_late=(t.tt291.ROOT/(r+'.json.gz') for r in ('before','after'))
    outer_mid=t.tt287.ROOT/'after.json.gz'
    return {11352:{'mid':archived(core_mid,11352),'fifo':archived(core_late,11352)},
             10756:{'mid':archived(outer_mid,10756),'fifo':archived(t.ROOT/'probe-fifo.json.gz',10756)}}


def motion_class(tag):
    if tag[0]!='live':
        return 'inherited'
    n=tag[1]
    return ('turnover291' if n>t.stamp(t.MID) else 'ordinary287' if n>t.stamp(t.OLDER)
            else 'TT275' if n>t.stamp(t.lineage.BASE) else 'older')


@lru_cache(maxsize=4)
def bank_archive(role):
    return load_rows(t.FILES[role])


@lru_cache(maxsize=1)
def factual_marks():
    return {t.earlier.signature(v) for v in bank_archive('fifo')}


def first_offer(row,role=None):
    offers=row['placements']['delivered']
    if not offers:
        return None
    offer=offers[0]
    touch=offer['near_contact']
    prefix=[]
    for note in row.get('tt294_ancestry',[]):
        if touch and note['tick']/60>touch['time']+1/60:
            continue
        root=note['lineage'][-1] if note['lineage'] else {}
        if root.get('kind')=='retrieval':
            labels=root['prior']['matches']
            for v in labels:
                f=bank_archive(role)[v['slot']] if role in ROLE else None
                m=t.earlier.signature(f) if f is not None else None
                if f is not None and list(f[2])!=v['tag_values']:
                    raise ValueError('Read-only issued label does not index the same retained bank row')
                prefix.append(dict(tick=note['tick'],source=note['chosen_source'],tag=v['tag_values'],
                                   acquisition=motion_class(v['tag_values']),exact_row_sha256=m,
                                   already_in_factual_fifo=(m in factual_marks()) if m else None))
    settled=next((a for a in row['events'] if a['kind']=='separation' and a.get('collider')=='learner_racket'
                  and touch['time']<=a['time']),None) if touch else None
    return dict(id=row['shot']['id'],actual_arrival=arrival(row['events'],offer),sector=offer['selected_sector'],
                measured_receive_line=offer['receive_line'],touched=bool(touch),first_paid=bool(offer['near_landed']),
                answered=bool(offer['near_landed'] and len(offers)>1),native_outgoing_mps=settled['velocity'] if settled else None,
                seconds=row['tt243']['native_game_s'],chosen_memory_roots=prefix,
                whole_or_diagnostic_own=row['score']['learner'],whole_or_diagnostic_far=row['score']['opponent'])


def source_probes():
    baseline=known(); emit={str(i):{} for i in t.CASES}
    for ident in t.CASES:
        records=baseline[ident]|{r:archived(t.ROOT/f'probe-{r}.json.gz',ident) for r in ROLE if r!='fifo'}
        for r, (_,value) in records.items():
            detail=first_offer(value,r)
            emit[str(ident)][r]=detail
        common=emit[str(ident)]
        if not all(common.values()) or len({u['actual_arrival'] for u in common.values()})!=1:
            raise ValueError('A diagnostic changed the actual first shot or failed to offer it')
    return emit


def tape(role,p):
    f=t.ROOT/f'held-{role}.json.gz'; d=_read(f); b=t.FILES[role]
    bank=_read(b)['rows'][-1]['memory']['after']
    if (d['cards']!=p['assessment'] or len(d['rows'])!=len(p['assessment'])
            or d['carry_sha256']!=_hash(b) or d['plan_sha256']!=_hash(t.PLAN) or d['cap']!=p['cap']
            or d['mode']!='frozen' or any(r['memory']['before']!=bank or r['memory']['after']!=bank for r in d['rows'])):
        raise ValueError('Not all fixed fresh full games are complete')
    return d


def held_stats(doc):
    r=doc['rows']; own=[v['score']['learner'] for v in r]; far=[v['score']['opponent'] for v in r]
    tags=defaultdict(Counter); ledger=Counter(); farfail=[]; miss=[]
    for c,row in zip(doc['cards'],r,strict=True):
        native=row['placements']['delivered']; pressure={o['leg']:o for o in row['tt278']}
        for j,w in ordinary_requests(row,pressure).items():
            tally_requests(w,ledger)
            if not w['actual']:
                farfail.append(dict(id=c['id'],leg=j,legal_feed=w['legal_feed'],stop=row['events'][-1]['kind'],
                                    reason=row['events'][-1].get('reason')))
        for o in native:
            proof=pressure[o['leg']]; cls=box_outer(o,proof); paid=bool(o['near_landed']); k=tags[cls]
            k['offers']+=1;k['touches']+=bool(o['near_contact']);k['paid']+=paid
            if not paid:
                miss.append(dict(id=c['id'],leg=o['leg'],opening=o['leg']==0,spatial=cls,
                                 native_arrival=arrival(row['events'],o),sector=o['selected_sector'],
                                 touched=bool(o['near_contact']),measure=o['receive_line'],
                                 actual_offered_bounce=o['near_bounce']['location'],
                                 natural_end_reason=row['events'][-1].get('reason')))
    return dict(own=own,far=far,total=sum(own),median=float(np.median(own)),best=max(own),zeros=own.count(0),
                at_least={str(k):sum(x>=k for x in own) for k in (5,15,30,100)}, no_opening=far.count(0),
                delivery=dict(ledger),undelivered=farfail,actual_region_stats=dict(tags),native_near_misses=miss,
                cpu_s=sum(x['runtime_cpu_s'] for x in r),wall_s=sum(x['tt287']['wall_s'] for x in r),
                native_s=sum(x['tt243']['native_game_s'] for x in r))


def pair(a,b):
    rec=[]; count=defaultdict(Counter)
    for c,u,v in zip(a['cards'],a['rows'],b['rows'],strict=True):
        shared=t.tt287.same_offers(u,v)
        space=[]
        for r in (u,v):
            space.append({o['leg']:box_outer(o,w) for o,w in zip(r['placements']['delivered'],r['tt278'],strict=True)})
        for q in shared:
            where=[d[q[k]] for d,k in zip(space,('before_leg','after_leg'),strict=True)]
            kind=f'{int(q["near_paid"][0])}_to_{int(q["near_paid"][1])}'
            count['all'][kind]+=1
            count['opening' if q['before_leg']==q['after_leg']==0 else 'later'][kind]+=1
            if all(c.startswith('outer_') for c in where):
                count['both_verified_outer'][kind]+=1
            if where==['inner_core','inner_core']:
                count['both_core'][kind]+=1
            q['physical_region']=where
        rec.append(dict(id=c['id'],own=[r['score']['learner'] for r in (u,v)],far=[r['score']['opponent'] for r in (u,v)],
                        blank=[not r['placements']['delivered'] for r in (u,v)],
                        first_control_direct_difference=t.lineage.first_diff(u,v),actual_shared=shared))
    d=[r['own'][1]-r['own'][0] for r in rec]
    n=max(range(len(d)),key=lambda i:abs(d[i])); k=max(range(len(d)),key=lambda i:d[i])
    return dict(per_start=rec,all=paired_delta(d),actual_matched_pay=dict(count),
                minus_largest_absolute=dict(id=rec[n]['id'],summary=paired_delta(d[:n]+d[n+1:])),
                minus_largest_increase=dict(id=rec[k]['id'],summary=paired_delta(d[:k]+d[k+1:])) if d[k]>0 else None)


def report(full):
    p=t.checked(); data=source_probes()
    if not full:
        _write(t.ROOT/'probe-results.json',dict(protocol=_hash(t.PLAN),probes=data))
        return
    exam={r:tape(r,p) for r in ROLE}
    held={k:held_stats(v) for k,v in exam.items()}
    result=dict(protocol=_hash(t.PLAN),analysis_sha256=_hash(Path(__file__)),probes=data,held=held,
                comparisons={f'{b}_vs_{a}':pair(exam[a],exam[b]) for a,b in (
                    ('fifo','coverage'),('fifo','age_random'),('age_random','coverage'))},
                sources={k:_hash(t.ROOT/f'held-{k}.json.gz') for k in ROLE})
    _write(RESULT,result)
    print('TT294', {k:(v['own'],v['total'],v['median']) for k,v in held.items()},flush=True)


def verify():
    p=t.checked(); rec=_read(RESULT)
    if rec['protocol']!=_hash(t.PLAN):
        raise ValueError('Do not verify a differently scoped screen')
    native={}
    for role in ('coverage','age_random'):
        d,row=archived(t.ROOT/f'probe-{role}.json.gz',11352)
        if first_offer(row)['answered']:
            q=t.tt287.fresh.replay_record(role,d,row)
            if q['clearance']['penetration_samples'] or q['clearance']['samples']<=0:
                raise ValueError('Core repair did not survive exact native replay')
            native[role]=dict(scope='Known diagnostic, not held',native=q)
    # The earliest genuine fresh payoff gain of a coverage bank against
    # factual FIFO is an independent motor-tape witness, not a new assessment.
    r=rec['comparisons']['coverage_vs_fifo']
    found=next((dict(id=q['id'],**v) for q in r['per_start'] for v in q['actual_shared'] if v['near_paid']==[False,True]),None)
    if found is not None:
        i=found['id']; roles=['fifo','coverage']
        other=next(q for q in rec['comparisons']['coverage_vs_age_random']['per_start'] if q['id']==i)
        if any(v['incoming_sha256']==found['incoming_sha256'] and v['near_paid']==[False,True] for v in other['actual_shared']):
            roles.append('age_random')
        for k in roles:
            d,row=archived(t.ROOT/f'held-{k}.json.gz',i)
            q=t.tt287.fresh.replay_record(k,d,row)
            if q['clearance']['penetration_samples'] or q['clearance']['samples']<=0:
                raise ValueError('New held paired payoff did not survive exact native replay')
            native[f'held_{k}']=dict(scope='Earliest exact fresh gain for coverage over factual',native=q)
    _write(NATIVE,dict(results=_hash(RESULT),earliest_new_factual_match=found,replayed=native))


if __name__=='__main__':
    s=ArgumentParser(description=__doc__);s.add_argument('stage',choices=('probe','report','verify'))
    k=s.parse_args().stage
    verify() if k=='verify' else report(k=='report')
