"""Small physical audit and exact timing ledger for the TT336 later shot scout."""
from pathlib import Path

from . import tt326_verify_native as native
from . import tt336_exact_later_repertoire as s
from .tt4_transfer_trial import _hash, _read, _write


def report():
    p=s.checked(); r=_read(s.ROOT/'results.json')
    if not r['complete'] or r['plan_sha256']!=_hash(s.PLAN):raise ValueError('Wait for all fixed and conditional branches')
    cases={(q['release'],q['leg']):q for q in p['cases']}
    ledger=[]; control=None
    for w in r['observations']:
        f,h=w['source_actions']; f=Path(f)
        if _hash(f)!=h:raise ValueError('Actual action tape changed')
        d=_read(f); a=d['rows'][0]; i,j=w['id'],w['leg']; c=cases[(i,j)]
        old,arch,card=s.archived(Path(c['source']),i)
        if any(d[k]!=old[k] for k in ('ready','variant','budget','optical_sha256')):
            raise ValueError('Original near camera/ready/controller settings differ')
        requests=a['placements']['requested']; offers=s.offers(a)
        faults=[]; blank=[]
        for ix,q in enumerate(requests):
            if q['leg'] in offers:continue
            stop=requests[ix+1]['time_s'] if ix+1<len(requests) else float('inf')
            accepted=any(e['kind']=='legal_return' and e['side']==1 and q['time_s']<=e['time']<stop for e in a['events'])
            (faults if accepted else blank).append(q['leg'])
        actual=offers.get(j); aux=w['physical']['tt324'] if actual else {}
        span=next(iter(aux.get('complete_depth',{}).values()),None)
        first=w['first_distinct_issued_command']
        ledger.append(dict(id=i,leg=j,bank=w['role'],phase=w['assigned'],matched=w['exact_target'],
                           seen_primary=aux.get('primary'),actual_complete_depth=span,
                           past_plane_middle=(bool(span and max(abs(z) for z in span['x'])<=.25 and span['z'][1]<1)
                                              if w['assigned']=='untouched' else None),
                           first_changed_after_bounce_s=first*s.DT-actual['near_bounce']['time'] if actual and first is not None else None,
                           changed_controls=w['changed_command_ticks'],maximum_command_delta=w['max_physical_command_change'],
                           receiving_touch=w['actual_touch'] is not None,paid=w['paid'],powered_answer=w['powered_answer'],
                           eligible_far_failures=faults,requested_without_eligible_feed=blank))
        if w['assigned']=='paid_control':
            control=native.replay(d,a,card,s.teacher.old.ORDINARY,clearance=False)
            if not (w['exact_target'] and j+1 in offers and offers[j]['near_landed'] and
                    next(t for t in control['trace'] if t['leg']==j)['paid']):
                raise ValueError('Reissued positive control did not preserve actual native payoff or answer')
    if control is None:raise ValueError('Lost independent credited reference')
    _write(s.ROOT/'physical-audit.json.gz',dict(protocol_sha256=_hash(s.PLAN),results_sha256=_hash(s.ROOT/'results.json'),
           output_rows=ledger,actual_cpu_s=sum(q['cpu_s'] for q in r['observations']),
           actual_simulated_s=sum(q['in_game_s'] for q in r['observations']),native_positive_control=control))


if __name__=='__main__':
    report()
