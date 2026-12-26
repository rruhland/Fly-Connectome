"""CL1506. Verify matched decisions, attribution and information isolation."""
from collections import Counter
import json
from pathlib import Path

import pytest

from scripts.continual import lesson_identity_recall as recall, lesson_identity_score as study


def data():
    prior, rows = study.split(study.load())
    return recall.Recall(prior.cues, prior.outcomes, prior.launches, prior.value), rows


def entries():
    return json.loads((recall.ROOT/'results.json').read_text())


@pytest.mark.parametrize('second', ['alternative', 'expanded'])
@pytest.mark.parametrize('initial', [0, 1])
def test_only_chosen_nominal_grade_reaches_next_choice(second, initial):
    prior, rows = data()
    first = study.play(prior, rows, second, initial, 'conditional')
    assert {t['action'] for t in first} == {0, 1}
    for r, t in zip(rows, first, strict=True):
        current = study.SESSIONS[(initial+study.phase(r['game'])) % 2]
        selected = second if t['action'] else 'original'
        for s in study.SESSIONS:
            for name, arm in r[s]['arms'].items():
                if s != current or name != selected:
                    arm['legal'] = not arm['legal']
                arm['wins'] = [not b for b in arm['wins']]
                arm['exit'] = None
                arm['contact'] = not arm['contact']
    replay = study.play(prior, rows, second, initial, 'conditional')
    for k in ('action', 'before', 'posterior', 'legal'):
        assert [t[k] for t in first] == [t[k] for t in replay]


def test_success_can_reverse_a_decision_on_same_unchanged_racket():
    prior, rows = data()
    trace = study.play(prior, rows, 'alternative', 0, 'conditional')
    steps = [t for t in trace if t['id'] == 12352]
    assert [t['action'] for t in steps] == [0, 1, 0, 1]
    assert [t['legal'] for t in steps] == [False, True, False, True]
    assert len({t['phase'] for t in steps}) == 1
    diff = study.play(prior, rows, 'alternative', 0, 'global')
    assert [t['action'] for t in diff if t['id'] == 12352] == [0, 1, 0, 1]


def test_single_lesson_mapping_and_opposing_cases():
    d = entries()
    for second, counts in [('alternative', (25, 3, 2, 0)), ('expanded', (22, 0, 7, 1))]:
        pairs = {}
        for row in d[second]['lesson']['trace']:
            assert row['source'] != row['target']
            for role in ('conditional', 'global', 'exchanged'):
                assert row[role]['choice'] == int(not row['win'])
            pairs.setdefault((row['source'], row['action']), []).append(row['win'])
        distribution = Counter(map(tuple, pairs.values()))
        assert tuple(distribution[k] for k in [(1, 0), (0, 1), (1, 1), (0, 0)]) == counts


def test_primary_and_transfer_attribution_reconstruct():
    d = entries()
    assert d.pop('cpu') > 0
    assert all(study.digest(Path(k)) == v for k, v in d.pop('pins').items())
    assert d == recall.score()
    assert d['decision'] == 'stop'
    for second, expected in [('alternative', [59, 59, 59, 47]), ('expanded', [63, 64, 65, 47])]:
        panel = d[second]['all']
        assert [panel['roles'][k]['legal'] for k in study.AUDITS] == expected
        assert panel['ceilings']['best'] == panel['ceilings']['known']
        assert panel['ceilings']['best_stable'] == panel['ceilings']['known_stable']+1
        for audit in panel['attribution'].values():
            assert audit['pooled']['n'] == 116
            assert audit['pooled']['changes'] == len(audit['differences'])
            assert audit['new_launch']['n'] == 30
            assert audit['switched']['n'] == 4
    omission = d['alternative']['all']['attribution']['omit']
    assert omission['faults']['gained'] == omission['wins']['lost'] == 2
    assert omission['faults']['lost'] == omission['wins']['gained'] == 0
