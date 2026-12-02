"""Let the corrected common-prefix diagnostic finish under the original ordinary law."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt326_common_reply as q
from . import tt326_supported_left_course as t
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=q.ROOT/'full'
PLAN=ROOT/'protocol.json'
WITNESS=14113


def seal():
    short=_read(q.PLAN)
    result=_read(q.ROOT/'results.json')
    if result['plan']!=_hash(q.PLAN) or result['actually_compared']!=4:
        raise ValueError('Need all original genuinely matched native second receives')
    pins=(q.PLAN,q.ROOT/'results.json',q.ROOT/'mixed.json.gz',q.ROOT/'entry.json.gz',q.reference(),Path(q.__file__),Path(__file__))
    doc=dict(assessment=short['assessment'],shots=short['shots'],cap=t.g.CAP,
             pins={str(z):_hash(z) for z in pins}, source_plan=_hash(q.PLAN),
             scope='Complete original four physically eligible assigned short invitations, same true first official award '
                   'enters permanently mixed continuation. Preserve archived original full entry points as controls; '
                   'certify exact prefix equality through prior near outcomes. Known demonstrated 14113 is postselected '
                   'for one exact action-only native answer witness, not a new held chance or randomized causal estimate.')
    ROOT.mkdir(parents=True,exist_ok=True)
    if PLAN.exists() and _read(PLAN)!=doc:raise ValueError('Fixed continuation roster changed')
    if not PLAN.exists():_write(PLAN,doc)
    return doc


def run():
    p=seal()
    with patch.object(q,'PLAN',PLAN),patch.object(q,'ROOT',ROOT),patch.object(q,'CAP',p['cap']),patch.object(q,'seal',lambda:p):
        q.run('mixed')


def same_prefix(short, full):
    n=len(short['actions'])
    return len(full['actions'])>=n and short['actions']==full['actions'][:n] and (
        digest_json(short['events'])==digest_json([e for e in full['events'] if e['time']<=n/60+1e-8]))


def native_answer(doc,r):
    c=r['placements']['card'];o=r['placements']['delivered']
    start=process_time()
    if len(o)<3 or not o[1]['near_landed']:
        return dict(id=c['id'],legal_third_receipt=False,native_not_attempted=True)
    when=o[2]['near_bounce']['time']; tick=int(np.ceil(when*60-1.e-8))
    expected=[e for e in r['events'] if e['time']<=tick/60+1e-8]
    with (patch.object(t.OP,'portfolio',t.old.ORDINARY),t.old.centered(doc['ready']),t.old.driver.enabled(),
          closing(t.OP.arena()) as a):
        a.launch(r['shot'],card=c);a.partner.reset(seed=c['seed'])
        for u in r['actions'][:tick]:a.exchange(u,np.zeros(5))
        now=a.point_placements()['delivered']; events=a.events
        if len(now)!=3 or not now[1]['near_landed'] or digest_json(expected)!=digest_json(events):
            raise ValueError('Native short actual legal response differed')
        z=t.audit(events,opening_side=1)
        if z['learner']!=2 or z['opponent']!=3 or any(t.arrival(events,x)!=t.arrival(r['events'],y) for x,y in zip(now,o[:3],strict=True)):
            raise ValueError('A genuine next legal far response was not reproduced')
        return dict(id=c['id'],legal_third_receipt=True,control_prefix_ticks=tick,simulated_s=float(a.data.time),
                    cpu_s=process_time()-start,official_score=[z['learner'],z['opponent']],
                    actual_events_digest=digest_json(events),actual_arrivals=[t.arrival(events,x) for x in now],
                    paid_low_second=now[1]['near_contact']['ball'],native_events=events)


def report():
    p=seal(); f=ROOT/'mixed.json.gz';doc=_read(f)
    if doc['cards']!=p['assessment'] or len(doc['rows'])!=len(p['assessment']) or doc['plan_sha256']!=_hash(PLAN):
        raise ValueError('Wait for all complete original common-prefix points')
    a={r['shot']['id']:r for r in _read(q.reference())['rows']}
    s={r['shot']['id']:r for r in _read(q.ROOT/'mixed.json.gz')['rows']}
    e={r['shot']['id']:r for r in _read(q.ROOT/'entry.json.gz')['rows']}
    ledger=[]; witness=None
    for r in doc['rows']:
        i=r['shot']['id']; original=a[i]; mid=s[i]; old=e[i]
        if not same_prefix(mid,r) or not same_prefix(old,original):
            raise ValueError('Full game changed a previously verified actual short trajectory')
        y=q.receipts(r); x=q.receipts(original)
        if t.arrival(r['events'],y[1])!=t.arrival(original['events'],x[1]):
            raise ValueError('Changed exact second actual flight')
        if i==WITNESS:witness=native_answer(doc,r)
        ledger.append(dict(id=i,entry_score=[original['score']['learner'],original['score']['opponent']],
            switched_score=[r['score']['learner'],r['score']['opponent']],shared_second=t.arrival(r['events'],y[1]),
            near_second=[x[1]['near_landed'],y[1]['near_landed']],third_legal_delivery=[2 in x,2 in y],
            natural_terminal=[original['events'][-1],r['events'][-1]],cpu_s=r['runtime_cpu_s'],
            elapsed_s=r['events'][-1]['time'],previously_verified_short_prefix=True))
    if witness is None:raise ValueError('Missing known full continuation witness')
    _write(ROOT/'results.json',dict(plan=_hash(PLAN),source=_hash(f),score_ledger=ledger,native_short_reply_witness=witness))
    for row in ledger:print('TT326 shared full',row['id'],row['entry_score'],row['switched_score'],row['third_legal_delivery'])
    print('TT326 shared earned witness',witness['id'],witness['legal_third_receipt'])


if __name__=='__main__':
    m=ArgumentParser(description=__doc__);m.add_argument('step',choices=('run','report','seal'));k=m.parse_args().step
    if k=='run':run()
    elif k=='report':report()
    else:seal()
