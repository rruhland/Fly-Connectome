"""Audit an independent held conversion and real proximal-practice face states."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt292_face_curriculum as course, tt288_face_entry_audit as contact
from . import tt287_ordinary_cell_learning as prior, tt37_joint_report as proof
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

ROOT=course.ROOT
REFERENCE=10756


def observe(d, c, r, stage=None, *, role, source):
    o=r['placements']['delivered'][0]
    receipt=contact.native_key(o)
    packet=dict(path=str(source),release=c['id'],leg=0,label=role,native_receipt=receipt)
    def portfolio(card,leg,fallback=True):
        return course.menu(card,leg,stage) if stage else course.ORDINARY(card,leg,fallback)
    with patch.object(course.opponent,'portfolio',portfolio):
        x=contact.replay(packet,d['ready'],c,r)
        with patch.object(proof,'arena',course.opponent.arena):
            safe=proof.replay_case(d['ready'],'random',c,r)
        assert safe['event_sha256']==digest_json(r['events']) and safe['clearance']['penetration_samples']==0
    hit=o['near_contact']
    ms=None if not hit else 1000.*(hit['time']-o['near_bounce']['time'])
    _write(ROOT/(role+'-replay.json.gz'),x)
    answer = len(r['placements']['delivered'])>=2
    return dict(role=role,id=c['id'],source=str(source),source_sha256=_hash(source),receipt=receipt,
                landing=o['near_landed'],answer=answer,first_bounce_to_face_ms=ms,
                native_hit_xyz=None if not hit else hit['ball'],native_blade_xyz=None if not hit else hit['racket'],
                observed_face=x['front_face_crossing'],force=x['native_contact'],initial_rgb=x['first_usable'],
                departure=None if not x['departure'] else x['departure']['velocity'],physical_CAD=safe)


def reference():
    results={}
    for role in ('before','after'):
        file=prior.ROOT/(role+'.json.gz')
        d=_read(file); c=next(c for c in d['cards'] if c['id']==REFERENCE)
        r=d['rows'][d['cards'].index(c)]
        q=observe(d,c,r,role='tt287-'+role,source=file)
        results[role]=q
        print('independent 10756',role,q['first_bounce_to_face_ms'],q['force'],q['departure'],flush=True)
    assert results['before']['receipt']==results['after']['receipt']
    _write(ROOT/'independent-10756.json',results)


def phases():
    detailed=[]
    for name in (*course.STAGES,'frozen-availability','held-entrance','held-carried'):
        source=ROOT/(name+'.json.gz')
        if not source.exists():
            continue
        d=_read(source)
        if len(d['cards'])!=len(d['rows']):
            raise ValueError('No audit of an incomplete phase')
        stage=course.STAGES[0] if name=='frozen-availability' else name if name in course.STAGES else None
        choose=[(c,r) for c,r in zip(d['cards'],d['rows'],strict=True)
                if (r['tt292']['qualification'] or stage is None and r['placements']['delivered'])]
        choose=choose[:(2 if name in ('slow-high','held-entrance','held-carried') else 1)]
        for c,r in choose:
            q=observe(d,c,r,stage,role=f'{name}-{c["id"]}',source=source)
            detailed.append(q)
            print(name,c['id'],q['first_bounce_to_face_ms'],q['force'],q['departure'],flush=True)
    _write(ROOT/'native-proof.json',dict(checked=detailed))


def changed():
    """Verify one actual learned first-stroke change without calling it a score gain."""
    out=[]
    for label in ('frozen-availability','slow-high'):
        p=ROOT/(label+'.json.gz')
        d=_read(p)
        c=next(x for x in d['cards'] if x['id']==11805)
        out.append(observe(d,c,d['rows'][d['cards'].index(c)],course.STAGES[0],
                           role='easy-11805-'+label,source=p))
    assert out[0]['receipt']==out[1]['receipt']
    _write(ROOT/'easy-same-ball-change.json',dict(replays=out))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('reference','phases','changed'))
    {'reference':reference,'phases':phases,'changed':changed}[p.parse_args().stage]()
