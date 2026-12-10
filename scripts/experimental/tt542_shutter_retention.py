"""Reassess one frozen camera-only shutter on the original paid TT489/503 roster."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from . import tt537_dense_streaks as S
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json

ROOT=Path('artifacts/tt542_shutter_retention')
PLAN=ROOT/'protocol.json';BASE=Path('artifacts/tt503_factored_servo/retention')
ORIGIN=BASE/'protocol.json';SENTINEL=ROOT/'disabled-parity.json';REPORT=ROOT/'results.json'

def stock(i):return BASE/f'streak-{i:02d}-phased.json.gz'
def output(i):return ROOT/f'streak-{i:02d}-shutter.json.gz'

def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=h for f,h in p['pins'].items()):raise ValueError('Original paid baseline or shutter changed')
        return p
    orig=_read(ORIGIN);B=[_read(stock(i)) for i in range(24)]
    if len(orig['assessment'])!=24 or not _read(S.QUOTA)['admit']:raise ValueError('Need exact retained roster and fixed shutter')
    for i,d in enumerate(B):
        r=next((q for q in d['points'] if q['offers']),None)
        if d['plan']!=_hash(ORIGIN) or not d['complete'] or r is None or not r['counted_times']:
            raise ValueError('The archived 24/24 physical opening protection is not present')
        S.match.verify_stream(d,orig,i)
    files=[Path(__file__),Path(S.__file__),S.PLAN,S.QUOTA,Path(S.V.__file__),ORIGIN,BASE/'results.json',
           S.C.servo.phase.PLAN,S.C.servo.phase.WEIGHTS,*[stock(i) for i in range(24)]]
    p=dict(schema='tt542-fixed-shutter-reused-paid-tt489-tt503-retention',pins={str(f):_hash(f) for f in files},
        source_protocol=str(ORIGIN),assessment=orig['assessment'],shots=orig['shots'],
        continuation_ids=orig['continuation_ids'],seed=orig['seed'],policy='TT537 Shutter unchanged, original TT503 direct motor and TT478 opponent, no referee input to sensor or controller',
        development_or_fresh='Retrospective known previously paid 24 TT489 starts, not a fresh assessment. Archived exact TT503/30Hz physical actions/events/placements are baseline without generating replacement outcomes. One native engineering parity reissue and thereafter all 24 shutter streaks to actual fault. No retuning and no new enrollment.',
        outcomes='Loss on any true formerly paid opening is concrete skill loss. Judge pooled and width-specific complete scores, zeros and exact incoming; separate later altered trajectories. Independently reissue first matched paid opening that became an actual fault and diagnose timing/observed input and physical contact, without further choice.',
        first_stock_raw_rgb_archived=False)
    ROOT.mkdir(exist_ok=True);_write(PLAN,p)
    return p

def sentinel(core):
    p=seal();S.C.worker([core])
    a=_read(stock(0))['points'][0]
    b=S.point('stock',a['card'],a['shot'],0,0)
    same={k:digest_json(a[k])==digest_json(b[k]) for k in ('actions','events','placements','counted_times')}
    if not all(same.values()):raise ValueError('Disabled current TT503 disagrees with archived native baseline')
    _write(SENTINEL,dict(protocol_sha256=_hash(PLAN),archive_sha256=_hash(stock(0)),id=a['card']['id'],
        exact=same,camera_note='Original retained file stores signed actuation/events/placements, not raw RGB. Current disabled loop has zero odd captures.',
        odd_captures=b['captures'].get('rendered_1',0),installed_60hz_on=False,point_s=b['physical_s']))
    print('TT542 exact archived TT503 sentinel',a['card']['id'],len(b['actions']),flush=True)

def play(core,part,parts):
    p=seal();s=_read(SENTINEL)
    if s['protocol_sha256']!=_hash(PLAN) or not all(s['exact'].values()):raise ValueError('Need exact archived disabled reference')
    S.C.worker([core])
    for i in range(part,24,parts):
        f=output(i);d=_read(f) if f.exists() else dict(protocol_sha256=_hash(PLAN),shutter_audit_sha256=_hash(S.QUOTA),
                     index=i,role='shutter',points=[],complete=False,returns=0)
        if d['protocol_sha256']!=_hash(PLAN):raise ValueError('Different shutter or source')
        S.match.verify_stream(d,p,i)
        while not d['complete']:
            n=len(d['points'])
            if n and d['points'][-1]['reason']=='timeout':raise ValueError('Native timeout remains unresolved')
            card,shot=S.match.serve(p,i,n);q=S.point('shutter',card,shot,n,d['returns'])
            d['points'].append(q);d.update(complete=q['reason']=='arm_fault',returns=q['closing_count'])
            S.match.verify_stream(d,p,i);_write(f,d)
            if q['reason']=='timeout':raise ValueError('Actual unresolved timeout was preserved')
        print('TT542',i,p['assessment'][i]['id'],_read(stock(i))['returns'],d['returns'],flush=True)

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('seal','sentinel','play'))
    a.add_argument('--core',type=int,default=4);a.add_argument('--part',type=int,default=0)
    a.add_argument('--parts',type=int,default=2);r=a.parse_args()
    if r.stage=='seal':seal()
    elif r.stage=='sentinel':sentinel(r.core)
    else:play(r.core,r.part,r.parts)
