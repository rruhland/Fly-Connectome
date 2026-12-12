"""Check scores, source tapes, motor continuity and paired optics without rendering."""
import json
from pathlib import Path

import numpy as np

from . import tt1176_camera_review as check

ROOT = Path('artifacts/tt1266_oblique_pilot')
PLAN = ROOT/'protocol.json'
BASE, ELLIPSE, NEW = 'common134', 'ellipse', 'oblique'
read, digest = check.read, check.digest


def review():
    plan = read(PLAN)
    assert all(digest(Path(f)) == h for f, h in plan['pins'].items())
    assert all(digest(Path(f)) == h for f, h in read(check.PLAN)['pins'].items())
    deck = read(check.REFERENCE/'protocol.json')['deck']
    sample = read(ROOT/'matched.json.gz')
    drops = read(ROOT/'drops.json')
    assert sample['protocol'] == drops['protocol'] == digest(PLAN)
    assert len(sample['groups']) == plan['n'] == 8
    roles = BASE, NEW
    data = {k:dict(scores=[], tapes=[]) for k in roles}
    starts = {k:[] for k in roles}
    current = {k:read(check.DEFAULT) for k in roles}
    gaps = []
    for i, group in enumerate(sample['groups']):
        for role, directory, protocol in ((BASE, check.ROOT, check.PLAN), (NEW, ROOT, PLAN)):
            path = directory/f'{role}-{i:02}.json.gz'
            game = read(path)
            assert game['role'] == role and game['protocol'] == digest(protocol)
            assert game['index'] == i and game['fit'] == digest(check.FIT134)
            assert digest(current[role]) == game['before']
            assert game['end']['rule'] == current[role]['rule']
            current[role] = game['end']
            starts[role].append(check.audit(game, deck, plan['cap']))
            data[role]['scores'].append(game['returns'])
            data[role]['tapes'].append(digest(path))
            hardware = game['hardware'].copy()
            # TT1175 measured at setup, TT1266 at each game's end.
            gap = hardware.pop('gap_m')
            assert gap > .0025
            if role == BASE:
                control = hardware
            else:
                gaps.append(gap)
                assert hardware == control
        target = check.inputs(starts[BASE][-1][1])
        assert [r['t'] for r in group] == list(target)
        for row in group:
            original = target[row['t']]
            assert row['evaluation'] == original['evaluation']
            assert row['estimates'][BASE] == original['estimates'][BASE]
            assert set(row['estimates']) == {BASE, ELLIPSE, NEW}
            assert all(v is None or (len(v) == 6 and np.isfinite(v).all())
                       for v in row['estimates'].values())
    for role in roles:
        data[role]['total'] = sum(data[role]['scores'])
    stats = {k:check.optical(k, sum(sample['groups'], [])) for k in (BASE, ELLIPSE, NEW)}
    by_start = [{k:check.optical(k, group) for k in stats} for group in sample['groups']]
    live = check.pair(BASE, NEW, data, starts)
    for view in ('hybrid', 'wrist'):
        source = read(Path(f'artifacts/tt1145_unseen_dynamics/{view}-geared-0.json.gz'))
        d = drops['drops'][view]
        assert d['rgb'] == source['trial']['rgb_sha256'] and d['score'] == source['trial']['score']
        assert d['updates'] == source['after']['trials'] > 0
        assert d['controls'] == source['trial']['ticks']
    return dict(protocol=digest(PLAN), script=digest(Path(__file__)),
                matched_sha256=digest(ROOT/'matched.json.gz'), replay=stats,
                replay_by_start=by_start, live=live, records=data,
                endpoint_gap_m=gaps, drop_sha256=digest(ROOT/'drops.json'), drops=drops['drops'])


if __name__ == '__main__':
    result = review()
    (ROOT/'summary.json').write_text(json.dumps(result, separators=(',', ':'))+'\n')
    print(result['replay'], result['live'], result['drops'])
