"""Pair exact native incoming balls across fully audited TT257 frozen memory ages."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from .tt258_receive_contract import ROOT
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt111_course_report import paired_delta


def arrival(event_list, offer):
    t0=offer['far_contact']['time']; t1=offer['near_bounce']['time']
    departure=next(e for e in event_list if e['kind']=='separation' and e.get('collider')=='rival_racket'
                   and t0<=e['time']<=t1)
    # None of the receiver's blade states or optical tracking observations is included.
    return digest_json([offer['far_contact'],departure,offer['near_bounce']])


def compare(root=ROOT):
    files={x:root/(f'tt257-{x}.json') for x in ('initial','after')}
    audits={k:_read(p) for k,p in files.items()}
    tapes={}
    for k,rec in audits.items():
        if not rec['complete'] or _hash(Path(rec['source']))!=rec['source_sha256']:
            raise ValueError('Physical score/offer audit is missing or source changed')
        tape=tapes[k]=_read(Path(rec['source']))
        if [(r['card'],r['events_sha256']) for r in rec['rows']] != [
            (c,digest_json(r['events'])) for c,r in zip(tape['cards'],tape['rows'],strict=True)
        ]:
            raise ValueError('Actual evidence and source row no longer correspond')
    old=tapes['initial'];new=tapes['after']; n=len(old['cards'])
    if old['cards']!=new['cards'] or len(set(c['id'] for c in old['cards']))!=n:
        raise ValueError('Need every matched distinct measured release')
    rows=[]; matched=Counter(); both_missing=0
    for c,a,b in zip(old['cards'],old['rows'],new['rows'],strict=True):
        x,y=(r['placements']['delivered'] for r in (a,b))
        exact=[]
        first=[arrival(z,offers[0]) if offers else None for z,offers in ((a['events'],x),(b['events'],y))]
        for p,q in zip(x,y):
            f,g=arrival(a['events'],p),arrival(b['events'],q)
            if f!=g:
                break
            paid=[p['near_landed'],q['near_landed']]
            matched[f'{int(paid[0])}/{int(paid[1])}']+=1
            exact.append(dict(leg=p['leg'],digest=f,paid=paid,
                              actual_touched=[v['near_contact'] is not None for v in (p,q)],
                              legal_bounce_xyz=p['near_bounce']['location']))
        first_command_diff=next((j for j,(u,v) in enumerate(zip(a['actions'],b['actions']))
                                 if not np.allclose(u,v,atol=1e-9,rtol=0.)),None)
        both_missing+=first==[None,None]
        rows.append(dict(id=c['id'],before=a['score']['learner'],after=b['score']['learner'],
                         far=[a['score']['opponent'],b['score']['opponent']],first_legal_hashes=first,
                         same_first=first[0]==first[1],first_command_diff=first_command_diff,common_prefix_offers=exact))
    report=dict(audit_sha256={k:_hash(p) for k,p in files.items()},n=n,
                metrics={k:v['game_results'] for k,v in audits.items()},
                delta=paired_delta([r['after']-r['before'] for r in rows]),
                same_first_no_offers=both_missing,
                same_first_legal=sum(r['same_first'] for r in rows)-both_missing,
                exact_common_prefix_offer_paid_before_after=dict(matched),rows=rows)
    _write(root/'tt257-matched.json',report)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    compare(p.parse_args().root)
