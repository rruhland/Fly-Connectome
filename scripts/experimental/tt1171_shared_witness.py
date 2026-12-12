"""Reissue every TT1170 point and inspect the adjacent jaws on the shared grip."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from . import tt1170_shared_streaks as trial, tt1054_witness as witness, tt1054_review as review
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

J, B, H, C, W = trial.J, trial.B, trial.H, trial.C, witness.W
ROOT = Path('artifacts/tt1171_shared_witness')


def path(view, i):
    return ROOT/f'{view}-{i:02}.json'


def selected(view):
    games = trial.completed(view)
    scores = [g['returns'] for g in games]
    longest = scores.index(max(scores))
    return games, longest


def replay(a, physical, local, view, game, cad):
    f = trial.path(view, game['index'])
    count, points = 0, []
    for row in game['points']:
        if cad:
            physical.gap = .025
        with C.S.C.NEAR.local.partner.enabled([]):
            point = witness.check(a, row, count, physical if cad else None, local if cad else None)
        assert point['stats']['far'] == row['offers']
        if cad:
            assert 0 < physical.gap < .025
            point['blade_assembly_m'] = physical.gap
        count = point['adjudication']['closing']
        points.append(point)
    assert count == game['returns'] and points[-1]['adjudication']['own_received_fault']
    proof = dict(script=_hash(Path(__file__)), source=_hash(f), protocol=_hash(trial.PLAN),
                 view=view, index=game['index'], points=points, returns=count,
                 opening=review.opening(game), controls=sum(p['controls'] for p in points),
                 answered=sum(p['stats']['answered'] for p in points),
                 contacts=sum(p['contacts'] for p in points))
    if cad:
        proof['cad'] = dict(samples=sum(p['samples'] for p in points),
                            blade_assembly_m=min(p['blade_assembly_m'] for p in points),
                            minimum_m=min(p['minimum_m'] for p in points))
    _write(path(view, game['index']), proof)
    print(view, game['index'], count, proof.get('cad'), flush=True)


def run(views):
    ROOT.mkdir(exist_ok=True)
    ready = _read(C.S.C.NEAR.source.PLAN)['ready']
    with (J.G.longer_neck(), patch.object(B.board, 'drawing', H.B.drawing),
          B.board.builder(B.SPEC), C.S.C.speed.fast_court(), W.court(ready) as (a, court),
          patch.object(C.S.M.C.core, 'draw', C.source.E.W.A.DRAW)):
        a.max_steps = 1000000
        _, hardware = B.hardware(a)
        assert hardware == _read(H.pilot.ROOT/'summary.json')['hardware']
        local = witness.old.local.BoxModule(a)
        assert np.max(local.joints_retained()) < .001
        physical = J.audit.Court(court.model)
        for view in views:
            games, longest = selected(view)
            for i, game in enumerate(games):
                replay(a, physical, local, view, game, i == longest)


def summarize(view):
    games, longest = selected(view)
    rows = []
    for i, game in enumerate(games):
        f = path(view, i)
        r = _read(f)
        assert r['source'] == _hash(trial.path(view, i)) and r['script'] == _hash(Path(__file__))
        assert r['protocol'] == _hash(trial.PLAN) and r['index'] == i and r['view'] == view
        assert r['opening'] == review.opening(game) and r['returns'] == game['returns']
        assert r['controls'] == sum(len(pt['actions']) for pt in game['points'])
        assert r['contacts'] == sum(e['kind']=='contact' for pt in game['points'] for e in pt['events'])
        assert r['answered'] == sum(max(0, pt['offers']-1) for pt in game['points'])
        for pt, record in zip(game['points'], r['points'], strict=True):
            assert record['events'] == digest_json(pt['events'])
            assert record['placements'] == pt['placements']
            assert record['stats']['near_score_times'] == pt['counted_times']
            assert record['adjudication']['reason'] == pt['reason']
        assert (i == longest) == ('cad' in r)
        if 'cad' in r:
            assert r['cad']['samples'] == sum(pt['samples'] for pt in r['points'])
            assert r['cad']['blade_assembly_m'] == min(pt['blade_assembly_m'] for pt in r['points']) > 0
            assert r['cad']['minimum_m'] == min(pt['minimum_m'] for pt in r['points']) > 0
        rows.append(dict(assignment=game['points'][0]['card']['id'], proof=_hash(f),
                         stretches=[len(p['counted_times']) for p in game['points']],
                         **{k:v for k, v in r.items() if k not in ('points','protocol','script','view')}))
    scores = [r['returns'] for r in rows]
    assert len(scores) == (4 if trial.stop(scores) else trial.N)
    end = games[-1]['end']['table']['state']
    return dict(scores=scores, total=sum(scores), zeros=scores.count(0), median=median(scores),
                stopped=trial.stop(scores), longest_point=max(max(r['stretches']) for r in rows),
                controls=sum(r['controls'] for r in rows), contacts=sum(r['contacts'] for r in rows),
                answered=sum(r['answered'] for r in rows), timing=end['n'], lessons=len(end['lessons']),
                games=rows)


def report():
    results = {v:summarize(v) for v in trial.VIEWS}
    assert _read(trial.ROOT/'wrist-start.json') == _read(trial.ROOT/'hybrid-start.json')
    wrist, hybrid = results['wrist']['games'], results['hybrid']['games']
    for first, second in zip(wrist, hybrid):
        assert first['assignment'] == second['assignment'] and first['opening'] == second['opening']
    files = [Path(m.__file__) for m in (trial, witness, witness.old, review, W, J.audit, witness.old.local)]
    files += [Path(__file__), trial.PLAN, *[trial.ROOT/f'{v}-start.json' for v in trial.VIEWS]]
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    out = dict(protocol=_hash(trial.PLAN), pins=pins, results=results, paired=min(len(wrist), len(hybrid)))
    _write(ROOT/'summary.json', out)
    for view, d in results.items():
        print(view, {k:v for k,v in d.items() if k != 'games'})


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('stage', choices=('run', 'report'))
    p.add_argument('--views', nargs='+', choices=trial.VIEWS, default=trial.VIEWS)
    args = p.parse_args()
    run(args.views) if args.stage == 'run' else report()
