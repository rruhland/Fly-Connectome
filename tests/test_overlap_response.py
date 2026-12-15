import json

import numpy as np

from scripts.continual import overlap_response as study


def test_only_disjoint_winning_sets_require_separate_choices():
    played = np.array([[[1, 0], [1, 1], [0, 0]], [[0, 1], [0, 1], [0, 1]]], dtype=bool)
    result = study.opportunity(played, np.array([1, 1, 2]))
    assert result['conflicts'] == [0]
    assert result['shared'] == 4 and result['separate'] == 5
    assert result['worst_omit'] == 0


def test_feedback_affects_only_next_decision():
    picks = np.tile(np.arange(3)[:, None], (1, 4))

    def simulate(last_signal):
        played = []

        def observe(i, action, estimate):
            assert estimate
            played.append(action)
            return False, [1., -.2, last_signal, 0.][i]

        actions, _, _ = study.play(picks, 'infer', observe)
        assert played == actions.tolist()
        return played

    assert simulate(1.) == [2, 1, 1, 1]
    assert simulate(-1.) == [2, 1, 1, 0]


def test_paired_replay():
    saved = json.loads((study.ROOT/'results.json').read_text())
    new = study.report()
    for r in (saved, new):
        r.pop('cpu')
    assert saved == new and not saved['advance']
    for fixture, target in [('stand', 72), ('clamp', 22)]:
        panel = saved['panels'][fixture]
        assert panel['ceilings']['paired']['shared'] == target
        assert all(not v['conflicts'] for v in panel['ceilings'].values())
        for order in panel['orders']:
            assert order['infer']['before']['ties'] == 1
            assert order['infer']['actions'][0] == order['pooled']['actions'][0]
