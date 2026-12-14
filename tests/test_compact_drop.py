import sys

import numpy as np

from scripts.continual import compact_drop as study
from scripts.continual.response_screen import read


def test_interrupted_flights():
    assert study.consecutive([]) == 0
    assert study.consecutive([2, 3]) == 0
    assert study.consecutive([1, 2, 4, 5]) == 2


def test_native_receipts_and_paired_starts():
    result = study.summarize()
    assert result == read(study.ROOT / 'summary.json')
    plan = read(study.PLAN)
    first = None
    for row in result['rows']:
        tape = read(study.ROOT / (row['profile'] + '-' + row['role'] + '.json.gz'))
        t = tape['trial']
        assert t['view'] == ('hybrid' if row['role'] == 'hybrid' else 'wrist')
        assert tape['before'] == dict(e=.8, g=9.81, bias=[0., 0.], trials=0)
        if first is None:
            first = t['events'][0]
        assert t['events'][0] == first
        assert all(t['physics'][key] == value for key, value in plan['profiles'][row['profile']].items())
        assert row['clearance_mm'] > 0
        assert len(t['actions']) == row['ticks']
        assert all(abs(u[5]) == 0. and max(map(abs, u)) <= .8 for u in t['actions'])
        proof = tape['proof']
        if 'simultaneous' in proof:
            assert t['events'][-1]['reason'] == 'drop'
            assert t['events'][-1]['collider'] == 'learner_handle'
            assert all(tm < t['events'][-1]['time'] for _, tm in proof['verified'])
        if row['role'] != 'hybrid':
            assert row['left'] == row['stereo'] == 0


def test_command_generation_from_public_receipts():
    saved = sys.getrecursionlimit()
    try:
        sys.setrecursionlimit(max(5000, saved))
        from scripts.experimental import tt2380_wrist_timing as source
    finally:
        sys.setrecursionlimit(saved)
    for path in study.ROOT.glob('*.json.gz'):
        d = read(path)
        actor, left = study.setup(source, d['limits'], d['role'])
        for (q, ref, pair, used), command in zip(d['history'], d['trial']['actions'], strict=True):
            u, stereo = study.public_step(actor, left, np.array(q), np.array(ref), pair)
            assert stereo == used and u.tolist() == command
        assert actor.bounce.state() == d['final']
