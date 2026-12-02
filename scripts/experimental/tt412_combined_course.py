"""Carry central and lateral corrections into full-stock reachable table tennis."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt409_lateral_course as lateral
from .tt4_transfer_trial import _hash, _read, _write

lesson = lateral.lesson
ROOT = Path('artifacts/tt412_combined_course')
PLAN = ROOT / 'protocol.json'
POOL = ROOT / 'combined.npz'
PARENT = lesson.CURRENT
CENTRAL = lesson.ROOT / 'practice-second-endpoint.npz'
LATERAL = lateral.previous('outer')
STOCK_DRAW = lesson.center.core.draw
STUDIES = ('practice', 'stock', 'central')
ROLES = {'stock': ('lateral','combined','trained'), 'central': ('central','trained')}


def enroll():
    if PLAN.exists():
        return _read(PLAN)
    source = lesson.center.mixed.h.old.base.low.pool
    raw = source.measured_launches(lesson.G.FEEDS)
    _, _, used, denied, bounds, _ = source.reference.candidate_pool()
    for path in lesson.G.manifests(before=412):
        for row in lesson.G.fresh.records(_read(path)):
            index = row.get('id', row.get('release'))
            if isinstance(index, int):
                denied.add(index)
            used.update(row[k] for k in ('seed','reply_seed') if isinstance(row.get(k), int))
    rng = np.random.default_rng(4121202)
    eligible = sorted(source.eligible(raw,denied,bounds), key=lambda i:source.rotate(raw[i])['pos_x'])
    # Each quarter of the measured opening-release distribution contributes to both sets.
    quarters = [rng.choice(group,9,replace=False).tolist() for group in np.array_split(eligible,4)]

    def seed():
        while True:
            n = int(rng.integers(1,2**30))
            if n not in used:
                used.add(n)
                return n

    def deck(ids):
        rng.shuffle(ids)
        cards = [dict(source.card(i,'full',j,seed()),opening='random',profile='reach',reply_seed=seed())
                 for j,i in enumerate(ids)]
        return dict(assessment=cards,shots={str(i):source.rotate(raw[i]) for i in ids},cap=lesson.G.CAP)

    practice = deck([i for q in quarters for i in q[:5]])
    held = deck([i for q in quarters for i in q[5:]])
    plan = dict(decks={'practice':practice,'stock':held,'central':held},seed=4121202,
                inputs={str(p):_hash(p) for p in (CENTRAL,LATERAL,PARENT)},
                laws={'stock':lesson.center.core.BOUNDS,'central':lesson.center.BOUNDS},
                training='Preserve shared ancestral rows once. Add both practiced sets of true joint corrections. '
                         'Use the original stock TT256 draw for all 20 new teaching games. Accumulate again using its real answered takeovers.',
                assessment='Play 16 new matched stock points (previous lateral, union, post-practice) and 16 central '
                           'retention points (previous central, post-practice), with the same original measured releases '
                           'and independent reply RNG. No teacher at evaluation. Do not select alternate training endpoints.')
    ROOT.mkdir(parents=True,exist_ok=True)
    for stage in STUDIES:
        folder=ROOT/stage
        folder.mkdir(exist_ok=True)
        _write(folder/('practice-plan.json' if stage=='practice' else 'held-plan.json'),plan['decks'][stage])
    _write(PLAN,plan)
    return plan


def combine():
    plan=enroll()
    if any(_hash(Path(f))!=digest for f,digest in plan['inputs'].items()):
        raise ValueError('Training ancestry changed')
    if POOL.exists():
        if _hash(POOL)!=_read(ROOT/'combined-fit.json')['sha256']:
            raise ValueError('Combined policy changed')
        return POOL
    with np.load(PARENT) as old,np.load(CENTRAL) as center,np.load(LATERAL) as side:
        n=len(old['groups'])
        common=('groups','delta','key')
        for key in common:
            if not all(np.array_equal(prior[key][:n],old[key]) for prior in (center,side)):
                raise ValueError('The two branches must have an identical ancestor in the same action frame')
        if set(center['groups'][n:]) & set(side['groups'][n:]):
            raise ValueError('Training releases overlap beyond the common ancestor')
        data={k:np.concatenate([center[k],side[k][n:]]) for k in common}
        _write(ROOT/'rows.json',dict(common=n,central=len(center['groups'])-n,lateral=len(side['groups'])-n))
    np.savez_compressed(POOL,**data)
    _write(ROOT/'combined-fit.json',dict(sha256=_hash(POOL),total=len(data['groups']),plan_sha256=_hash(PLAN)))
    return POOL


@contextmanager
def course(stage):
    plan=enroll()
    scope='practice' if stage=='practice' else 'held'
    draw=lesson.center.central_draw if stage=='central' else STOCK_DRAW
    with (patch.object(lesson,'ROOT',ROOT/stage),patch.object(lesson,'PLAN',PLAN),
          patch.object(lesson,'BLOCKS',('practice',)),
          patch.object(lesson,'seal',lambda:{'decks':{scope:plan['decks'][stage]}}),
          patch.object(lesson.center,'central_draw',draw)):
        yield scope


def play(stage,role):
    available={'central':CENTRAL,'lateral':LATERAL,'combined':combine()}
    if role=='trained':
        credit=_read(ROOT/'practice'/'practice-credit.json')
        available[role]=Path(credit['endpoint'])
        if _hash(available[role])!=credit['endpoint_sha256']:
            raise ValueError('Changed endpoint')
    with course(stage) as scope:
        if stage=='practice' and role=='combined':
            doc,path=lesson.exposure(scope,role,POOL)
            lesson.accrue(scope,doc,path,POOL)
        elif role in ROLES.get(stage,()):
            lesson.exposure(scope,role,available[role])
        else:
            raise ValueError('Unexpected role for stage')


def report():
    plan=enroll()
    status={}
    for stage,roles in ROLES.items():
        status[stage]={}
        for role in roles:
            tape=ROOT/stage/f'held-{role}.json.gz'
            deck=plan['decks'][stage]
            data=lesson.center.mixed.h.finished(tape,len(deck['assessment']))
            if data['cards']!=deck['assessment']:
                raise ValueError('Missing or changed launches')
            counts=Counter()
            with course(stage):
                games=[]
                for row in data['rows']:
                    info=row['tt386']
                    if row['searches'] or info['runtime_training_only_observer'] or info['candidate_rollouts']:
                        raise ValueError('Teacher at assessment time')
                    game=lesson.physical.tally(row,'central')
                    del game['exact_inputs']
                    counts.update(game['counts'])
                    games.append(game)
            values=np.array([g['return_count'] for g in games])
            arrivals=np.array([v for g in games for v in g['receive_lines']])
            status[stage][role]=dict(sha256=_hash(tape),counts=dict(counts),total=values.sum(axis=0).tolist(),
                                     median=float(np.median(values[:,0])),five=int(sum(values[:,0]>=5)),
                                     maximum=int(max(values[:,0])),scores=values.tolist(),games=games,
                                     xyz_v_quantiles=np.quantile(arrivals,[0,.1,.5,.9,1],axis=0).tolist())
            print(stage,role,status[stage][role]['total'],status[stage][role]['median'],status[stage][role]['five'])
    _write(ROOT/'results.json',dict(plan=_hash(PLAN),results=status))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(*STUDIES,'enroll','report'))
    p.add_argument('role',nargs='?',choices=('central','lateral','combined','trained'))
    args=p.parse_args()
    if args.stage=='enroll':
        combine()
    elif args.stage=='report':
        report()
    else:
        play(args.stage,args.role)
