"""Test post-hit damping on a wider, independently varied physical opponent."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt412_combined_course as wider, tt417_recovery_learning as recovery
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path('artifacts/tt418_wider_recovery')
PLAN=ROOT/'protocol.json'
MODEL=wider.ROOT/'practice'/'practice-endpoint.npz'
PUBLISHED=wider.ROOT/'stock'/'held-trained.json.gz'


def assign():
    if PLAN.exists():
        return _read(PLAN)
    old=recovery.center.mixed.h.old.base.low.pool
    raw=old.measured_launches(recovery.G.FEEDS)
    _,_,used,denied,bounds,_=old.reference.candidate_pool()
    for path in recovery.G.manifests(before=418):
        for row in recovery.G.fresh.records(_read(path)):
            ident=row.get('id',row.get('release'))
            if isinstance(ident,int):
                denied.add(ident)
            used.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k),int))
    rng=np.random.default_rng(4181202)
    pool=sorted(old.eligible(raw,denied,bounds),key=lambda i:old.rotate(raw[i])['pos_x'])
    ids=[int(i) for g in np.array_split(pool,4) for i in rng.choice(g,6,replace=False)]
    rng.shuffle(ids)
    def seed():
        while True:
            v=int(rng.integers(1,2**30))
            if v not in used:
                used.add(v)
                return v
    cards=[dict(old.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed()) for j,i in enumerate(ids)]
    fresh=dict(assessment=cards,shots={str(i):old.rotate(raw[i]) for i in ids},cap=recovery.G.CAP)
    decks={'published':wider.enroll()['decks']['stock'],'fresh':fresh}
    p=dict(seed=4181202,decks=decks,source=_hash(MODEL),prior=_hash(PUBLISHED),recovery=_hash(Path(recovery.__file__)),
           decision='Choose TT417 fixed damping based solely on paired central practice, then play all 24 new wider measured '
                    'starts and the 16 historical published wider controls. Same TT412 inbound control, full TT256 draw. '
                    'All assignments made before playing any wider damped points. No near planning, hidden ball or update during evaluation.')
    ROOT.mkdir(parents=True,exist_ok=True)
    for stage,d in decks.items():
        folder=ROOT/stage
        folder.mkdir(exist_ok=True)
        _write(folder/'held-plan.json',d)
    _write(PLAN,p)
    return p


@contextmanager
def setup(stage):
    p=assign()
    if _hash(MODEL)!=p['source'] or _hash(PUBLISHED)!=p['prior'] or _hash(Path(recovery.__file__))!=p['recovery']:
        raise ValueError('A controller or its reference changed')
    with (patch.object(recovery,'ROOT',ROOT/stage),patch.object(recovery,'ENTRY',MODEL),
          patch.object(recovery,'seal',lambda:{'decks':{'held':p['decks'][stage]}}),
          patch.object(recovery.center,'central_draw',wider.STOCK_DRAW)):
        yield


def run(stage,role):
    if stage=='published' and role=='entry':
        raise ValueError('Reuse the original actual TT412 tape')
    with setup(stage):
        recovery.play('held',role)


def report():
    out={}
    for stage in assign()['decks']:
        with setup(stage):
            dest=ROOT/stage
            files={'entry':PUBLISHED if stage=='published' else dest/'held-entry.json.gz','damp':dest/'held-damp.json.gz'}
            groups={}
            docs={}
            for role,f in files.items():
                d=docs[role]=_read(f)
                cards=assign()['decks'][stage]['assessment']
                if d['cards']!=cards or len(d['rows'])!=len(cards):
                    raise ValueError('Missing assigned point')
                groups[role]=recovery.grading.metrics(d)[0]
            receipts=[recovery.next_receipt(l,r) for l,r in zip(docs['entry']['rows'],docs['damp']['rows'],strict=True)]
            tally=Counter()
            for q in receipts:
                if q['second_same']:
                    tally[str(tuple(q['paid']))]+=1
            scores=np.array([[r['score']['learner'] for r in docs[k]['rows']] for k in ('entry','damp')])
            delta=scores[1]-scores[0]
            out[stage]=dict(roles=groups,files={k:_hash(f) for k,f in files.items()},exact_second=tally,receipts=receipts,
                            scores=scores.tolist(),up=int(sum(delta>0)),down=int(sum(delta<0)),ties=int(sum(delta==0)))
            print(stage,scores.sum(axis=1),np.median(scores,axis=1),np.sum(scores>=5,axis=1),dict(tally))
    _write(ROOT/'results.json',dict(plan_sha256=_hash(PLAN),panels=out))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('assign','published','fresh','report'))
    p.add_argument('role',nargs='?',choices=('entry','damp'))
    args=p.parse_args()
    if args.stage=='assign':
        assign()
    elif args.stage=='report':
        report()
    else:
        run(args.stage,args.role)
