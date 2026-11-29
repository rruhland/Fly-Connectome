"""Audit paid ordinary incoming lanes at consistent planes, then replay donors.

Classification here is evaluator-only. No classifier, native coordinate, source
ID or future reward is installed in a receiving policy.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/tt150_paid_center')
PLAN = ROOT/'corpus.protocol.json'
INVENTORY = ROOT/'inventory.json'
SOURCES = tuple(Path('artifacts')/p for p in (
    'tt42/learning.json.gz', 'tt46_season/learning.json.gz',
    'tt52_practice_dose/live-from-12.json.gz', 'tt52_practice_dose/live-from-48.json.gz',
    'tt80_continuous_games/live.json.gz', 'tt111_fresh_continuation/live-192.json.gz',
    'tt111_fresh_continuation/before.json.gz', 'tt111_fresh_continuation/after.json.gz',
    'tt119_short_experience/assessment-original.json.gz',
    'tt123_continual_transfer/post96.json.gz', 'tt123_continual_transfer/post288.json.gz',
    'tt123_continual_transfer/post288-active.json.gz',
    'tt130_search_transfer/ordinary-after-search.json.gz',
    'tt143_carry_the_teacher/assessment.json.gz', 'tt143_carry_the_teacher/ordinary.json.gz',
    'tt143_carry_the_teacher/teacher.json.gz'))


def read(path):
    blob = path.read_bytes()
    return json.loads(gzip.decompress(blob) if path.suffix=='.gz' else blob), hashlib.sha256(blob).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(',', ':'))+'\n')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def project(line):
    x,y,z = line['xyz']; vx,vy,vz = line['velocity']
    if vy >= 0 or y < -1.53:raise ValueError('Expected the archived incoming upstream line')
    dt = (-1.53-y)/(.98*vy)
    # Same estimated flight duration as the established vertical metric. Equal
    # horizontal damping gives dx/dy=vx/vy; also retain the undamped-x proxy.
    return x+(vx/vy)*(-1.53-y), z+vz*dt-4.905*dt*dt, x+vx*dt


def category(x,z):
    return ('center' if abs(x)<.10 else 'wing')+('_low' if z<1. else '_other')


def freeze():
    selected, ignored = [], []
    ready = None
    for path in SOURCES:
        if not path.exists():
            ignored.append(dict(source=str(path), reason='not present'));continue
        doc, checksum = read(path)
        if len(doc['rows']) != len(doc['cards']):
            ignored.append(dict(source=str(path), reason='incomplete course'));continue
        if ready is None:ready = doc['ready']
        if doc['ready'] != ready:raise ValueError('Different receiving installation')
        if any(c.get('opening')!='random' or c.get('profile')!='reach' for c in doc['cards']):
            raise ValueError('Nonordinary incoming law in fixed corpus')
        if any(p['draw']!='random' for r in doc['rows'] for p in r['placements']['requested']):
            raise ValueError('Nonrandom delivery in fixed corpus')
        selected.append(dict(source=str(path), sha256=checksum, games=len(doc['rows']), mode=doc['mode']))
    record = dict(schema='tt150_paid_consistent_plane_corpus_v1', sources=selected, ignored=ignored,
        ready=ready, projection_plane_y_m=-1.53,
        rule='All completed named ordinary centered courses, no source selection by score or rare payment. Compare established upstream x(y=-1.10) plus projected deepz against both coordinates projected to y=-1.53. These are projection diagnostics, not measured fixed-plane truth; strongest putative interior payments require exact physical replay. Count actual paid offers and separately unique exact far-contact/table-bounce incoming fingerprints. No actual teacher/expanded-search course, altered clamp, old early-prep experiment or current incomplete source is included. Evaluator categories never become deployment features.')
    if PLAN.exists() and read(PLAN)[0]!=record:raise ValueError('Do not alter a frozen source corpus')
    write(PLAN, record)


def inventory():
    plan = read(PLAN)[0]
    matrix = Counter(); old_count=Counter(); new_count=Counter(); groups=defaultdict(list)
    sources, candidates, paid = [], [], 0
    for source in plan['sources']:
        doc, checksum=read(Path(source['source']))
        if checksum!=source['sha256']:raise ValueError('Changed frozen source')
        per_old=Counter(); per_new=Counter()
        for i,(card,row) in enumerate(zip(doc['cards'],doc['rows'],strict=True)):
            for offer in row['placements']['delivered']:
                line=offer.get('receive_line')
                if line is None:continue
                x,z,alternate=project(line)
                old=category(line['xyz'][0],z);new=category(x,z);landed=bool(offer['near_landed'])
                label='returned' if landed else 'missed'
                old_count[(old,label)]+=1;new_count[(new,label)]+=1
                per_old[(old,label)]+=1;per_new[(new,label)]+=1;matrix[(old,new,label)]+=1;paid+=1
                signature=fingerprint({k:offer[k] for k in ('far_contact','near_bounce')})
                contact=offer.get('near_contact')
                record=dict(source=source['source'],source_sha256=checksum,index=i,release=card['id'],
                    leg=offer['leg'],incoming_sha256=signature,returned=landed,
                    upstream_x=line['xyz'][0],projected_deep_x=x,projected_deep_z=z,
                    undamped_x_proxy=alternate,old_class=old,consistent_class=new,
                    actual_contact=None if contact is None else dict(time=contact['time'],
                        ball=contact['ball'],surface=contact['location'],incoming=contact['incoming']))
                groups[signature].append(record)
                if landed and z<1.015 and (abs(x)<.15 or abs(line['xyz'][0])<.10):candidates.append(record)
        sources.append(dict(source=source['source'],games=source['games'],
            old={f'{k[0]}_{k[1]}':v for k,v in per_old.items()},
            consistent={f'{k[0]}_{k[1]}':v for k,v in per_new.items()}))
    unique_old=Counter();unique_new=Counter()
    for group in groups.values():
        labels=[r['returned'] for r in group]
        # One real incoming geometry may have both successful/failed action
        # continuations. Keep that outcome diversity rather than winner-only.
        outcome='mixed' if any(labels) and not all(labels) else ('returned' if all(labels) else 'missed')
        unique_old[(group[0]['old_class'],outcome)]+=1
        unique_new[(group[0]['consistent_class'],outcome)]+=1
    result=dict(schema=plan['schema'],protocol_sha256=fingerprint(plan),sources=sources,
        actual_games=sum(s['games'] for s in plan['sources']),measured_offer_receipts=paid,
        exact_distinct_incoming=len(groups),
        old_counts={f'{k[0]}_{k[1]}':v for k,v in old_count.items()},
        consistent_counts={f'{k[0]}_{k[1]}':v for k,v in new_count.items()},
        class_migrations=[dict(old=a,consistent=b,outcome=c,count=n) for (a,b,c),n in sorted(matrix.items())],
        unique_old={f'{k[0]}_{k[1]}':v for k,v in unique_old.items()},
        unique_consistent={f'{k[0]}_{k[1]}':v for k,v in unique_new.items()},
        low_near_center_payments=sorted(candidates,key=lambda r:(r['projected_deep_z'],abs(r['projected_deep_x']))),
        actual_control_steps=0, scope=plan['rule'])
    write(INVENTORY,result)
    print('games',result['actual_games'],'offers',paid,'distinct',len(groups))
    print('old',result['old_counts']);print('consistent',result['consistent_counts'])
    print('reverse',[(r['source'],r['index'],r['leg'],r['upstream_x'],r['projected_deep_x'],r['projected_deep_z'])
        for r in result['low_near_center_payments'] if r['old_class']=='wing_low' and r['consistent_class']=='center_low'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('plan','inventory'))
    parser.add_argument('--protocol',type=Path,default=PLAN)
    parser.add_argument('--out',type=Path,default=INVENTORY)
    args=parser.parse_args()
    PLAN,INVENTORY=args.protocol,args.out
    freeze() if args.mode=='plan' else inventory()
