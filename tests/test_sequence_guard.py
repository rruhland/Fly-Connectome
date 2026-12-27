"""CL1930. Public signatures, receipt checks and ordinal audit."""
import json

import numpy as np

from scripts.continual import sequence_guard_score as score
from scripts.continual.sequence_guard_score import base, gate, games, read, screen


def history():
    return [[False, [.01, .5, 1., .07, 2., -.7], [0.]*5, [0.]*5] for _ in range(gate.WINDOW)]


def test_missing_or_short_history_abstains():
    h = history()
    assert gate.signature(h[:-1]) is None
    h[-1][1] = None
    assert gate.select(gate.compare(gate.signature(h), [])) is None


def test_disagreement_of_motion_or_ball_blocks_selection():
    h = history()
    lesson = gate.signature(h)
    assert gate.select(gate.compare(lesson, [lesson])) == 0
    h[1][2][0] = .25
    movement = gate.compare(gate.signature(h), [lesson])
    assert gate.select(movement, 'flight') == 0 and gate.select(movement) is None
    h = history()
    h[-1][1][0] += .1
    ball = gate.compare(gate.signature(h), [lesson])
    assert gate.select(ball, 'movement') == 0 and gate.select(ball) is None


def test_leave_one_out_and_stricter_selection():
    h = history()
    lesson = gate.signature(h)
    h[-1][1][0] += .06
    compare = gate.compare(gate.signature(h), [lesson])
    assert gate.select(compare) == 0 and gate.select(compare, radius=.5) is None
    assert gate.select(compare, omit=0) is None


def test_recompute_all_historical_candidates():
    d = json.loads(screen.OUT.read_bytes())
    lessons, _, origins = screen.learn(set())
    baseline = [read(base.path('fixed', i))['game'] for i in range(24)]
    assert screen.audit(baseline, lessons, origins, True) == d['rows']['1790']
    assert sum(r['flags']['all'] is not None for r in d['rows']['1790']) == 4


def test_ordinal_and_physical_counts():
    result = json.loads(score.OUT.read_bytes())
    assert all(score.digest(k) == h for k, h in result['pins'].items())
    primary = read(games.OUT)
    total, issued = 0, 0
    for i, r in enumerate(primary['rows']):
        assert i == r['i']
        g = (primary['changed'][str(i)] if r['source'] == 'native' else
             read(base.path(r['source'], i))['game'])
        assert base.audit.judge(g) == r['marks']
        assert g['returns'] == r['count']
        total += g['returns']
        issued += sum(len(p['actions']) for p in g['points'])
        if i:
            assert r['before'] == primary['rows'][i-1]['after']
    assert result['primary']['reissued'] == issued
    assert result['primary']['summary']['totals'][1] == total


def test_direct_and_later_counted_separately():
    result = json.loads(score.OUT.read_bytes())
    direct = [r for r in result['primary']['rows'] if r['cause'] == 'guard']
    assert len(direct) == 4
    assert all(r['handed_back'] and r['now'] and r['later_cues'] >= r['later'] for r in direct)
    assert sum(not r['before'] for r in direct) == 3
    assert all(max(r['errors'].values()) < 1.e-8 for r in direct)


def test_secondary_reproduces_prefix_and_older_interventions():
    from scripts.continual import sequence_guard_complete as extension, sequence_guard_chart as chart
    primary = read(games.OUT)
    strict = read(extension.OUT)
    assert len(strict['rows']) == 24
    assert [r['count'] for r in strict['rows'][:7]] == [r['count'] for r in primary['rows'][:7]]
    assert not any(t['accept'] is not None for t in strict['rows'][7]['trials'])
    result = json.loads(score.OUT.read_bytes())
    assert len(result['other']['rows']) == 5
    assert chart.draw(result) == chart.CHART.read_text()


def test_separate_native_witness_on_longest_game():
    from scripts.continual import sequence_guard_witness as witness
    record = json.loads(witness.OUT.read_bytes())
    assert all(score.digest(k) == h for k, h in record['pins'].items())
    game = read(witness.extension.OUT)['changed'][str(record['i'])]
    ready = read(base.path('fixed', 0))['ready']
    assert record['descriptor'] == witness.separate.inspect(game, ready)
    witness.separate.check_points(game, record['proof'])
