"""Widen one opponent dimension while carrying a single direct joint controller."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt408_central_accrual as lesson
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt409_lateral_course')
PLAN = ROOT / 'protocol.json'
STAGES = ('inner', 'outer', 'lateral', 'central')
SEED = 409120226
N = 12
RANGES = {'inner': (.06, .22), 'outer': (.13, .33), 'lateral': (0., .33)}
CENTRAL_DRAW = lesson.center.central_draw


def assign():
    if PLAN.exists():
        return _read(PLAN)
    pool = lesson.center.mixed.h.old.base.low.pool
    raw = pool.measured_launches(lesson.G.FEEDS)
    _, _, used, denied, bounds, _ = pool.reference.candidate_pool()
    for path in lesson.G.manifests(before=409):
        for r in lesson.G.fresh.records(_read(path)):
            ident = r.get('id', r.get('release'))
            if isinstance(ident, int):
                denied.add(ident)
            used.update(r[k] for k in ('seed', 'reply_seed') if isinstance(r.get(k), int))
    rng = np.random.default_rng(SEED)
    choices = sorted(i for i in pool.eligible(raw, denied, bounds) if i % 16 == 3)
    ids = rng.choice(choices, 3*N, replace=False).tolist()

    def seed():
        while True:
            n = int(rng.integers(1, 2**30))
            if n not in used:
                used.add(n)
                return n

    decks = {}
    for i,stage in enumerate(STAGES[:3]):
        group = ids[N*i:N*(i+1)]
        cards = [dict(pool.card(j,'full',k,seed()),opening='random',profile='reach',reply_seed=seed())
                 for k,j in enumerate(group)]
        decks[stage] = dict(assessment=cards, shots={str(j): pool.rotate(raw[j]) for j in group}, cap=lesson.G.CAP)
    decks['central'] = decks['lateral']
    plan = dict(decks=decks, seed=SEED, pupil_sha256=_hash(lesson.CURRENT), absolute_lateral_request_m=RANGES,
                other_axes='Identical central_draw sample for y, z, and speed. Achieved placements may differ on all axes.',
                study='Twelve real teaching points per stage with TT408 actual takeovers. Test both endpoints on the same '
                      '12 fresh measured launches at the old central and widened uniform lateral law. All games complete. '
                      'Track actual lateral reach, missed deliveries, and return counts. Height and speed widening follow separately.')
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,plan)
    for stage,deck in decks.items():
        folder=ROOT/stage
        folder.mkdir(exist_ok=True)
        _write(folder/('held-plan.json' if stage in STAGES[2:] else stage+'-plan.json'),deck)
    return plan


def draw(stage, card, leg):
    request = CENTRAL_DRAW(card,leg)
    if stage == 'central':
        return request
    rng=np.random.default_rng([card['reply_seed'] if leg else card['seed'], SEED, leg])
    lo,hi=RANGES[stage]
    lateral=rng.uniform(lo, hi) * (-1 if rng.random()<.5 else 1)
    return (lateral,*request[1:])


@contextmanager
def stage_context(stage):
    plan=assign()
    if _hash(lesson.CURRENT)!=plan['pupil_sha256']:
        raise ValueError('The enrolled direct controller changed')
    scope=stage if stage in STAGES[:2] else 'held'
    with (patch.object(lesson,'ROOT',ROOT/stage),patch.object(lesson,'PLAN',PLAN),
          patch.object(lesson,'BLOCKS',STAGES[:2]),
          patch.object(lesson,'seal',lambda:{'decks':{scope:plan['decks'][stage]}}),
          patch.object(lesson.center,'central_draw',lambda c,k:draw(stage,c,k))):
        yield scope


def previous(stage):
    path=ROOT/stage/(stage+'-credit.json')
    result=_read(path)
    checkpoint=Path(result['endpoint'])
    if _hash(checkpoint)!=result['endpoint_sha256']:
        raise ValueError('Carried checkpoint changed')
    return checkpoint


def run(stage, role):
    train=stage in STAGES[:2]
    if train and role!='teach' or not train and role=='teach':
        raise ValueError('Wrong role for the stage')
    current=lesson.CURRENT
    if stage=='outer':
        current=previous('inner')
    elif role=='trained':
        current=previous('outer')
    with stage_context(stage) as scope:
        doc,source=lesson.exposure(scope,role,current)
        if train:
            lesson.accrue(scope,doc,source,current)


def report():
    out={}
    for stage in STAGES[2:]:
        out[stage]={}
        with stage_context(stage):
            for role in ('entry','trained'):
                source=ROOT/stage/f'held-{role}.json.gz'
                doc=lesson.center.mixed.h.finished(source,N)
                if doc['cards']!=assign()['decks'][stage]['assessment']:
                    raise ValueError('Incomplete panel')
                games=[]; group=Counter(); lateral=[]
                distance_bands={name:Counter() for name in ('under_10_cm','10_to_20_cm','over_20_cm','no_crossing')}
                for r in doc['rows']:
                    if r['searches'] or r['tt386']['candidate_rollouts']:
                        raise ValueError('A near teacher participated')
                    g=lesson.physical.tally(r,'central')
                    del g['exact_inputs']
                    games.append(g)
                    group.update(g['counts'])
                    lateral.extend(s[0] for s in g['receive_lines'])
                    for receipt in g['tape_receipts']:
                        if 'receive_line' not in receipt:
                            continue
                        line=receipt['receive_line']
                        if line:
                            absolute=abs(line['xyz'][0])
                            band='under_10_cm' if absolute<.1 else '10_to_20_cm' if absolute<.2 else 'over_20_cm'
                        else:
                            band='no_crossing'
                        distance_bands[band][receipt['grade']]+=1
                scores=np.array([g['return_count'] for g in games])
                out[stage][role]=dict(scores=scores.tolist(),total=scores.sum(axis=0).tolist(),counts=dict(group),
                                      median=float(np.median(scores[:,0])),five=int(sum(scores[:,0]>=5)),
                                      achieved_lateral_m=np.quantile(lateral,[0,.1,.5,.9,1]).tolist(),
                                      actual_lateral_bands=distance_bands,all_offers=games,sha256=_hash(source))
                print(stage,role,out[stage][role]['total'],out[stage][role]['median'],out[stage][role]['achieved_lateral_m'])
    _write(ROOT/'results.json',dict(plan_sha256=_hash(PLAN),panels=out))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=(*STAGES,'assign','report'))
    p.add_argument('role',nargs='?',choices=('entry','trained','teach'))
    args=p.parse_args()
    if args.stage=='assign':
        assign()
    elif args.stage=='report':
        report()
    else:
        run(args.stage,args.role)
