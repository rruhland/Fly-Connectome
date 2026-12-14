import numpy as np
import pytest

from scripts.continual import command_context as study
from scripts.continual.transfer_confidence import table_probe


def test_selection_uses_current_command_and_separate_state():
    prior = study.Response()
    mem = study.MotorMemory(prior, 'context')
    steps = np.eye(5) * study.CUT * 2
    assert not mem.use_fast(steps).any()
    assert mem.use_fast(steps / 4).all()
    mem.select(steps[0] / 4).observe(np.zeros(5), np.zeros(5), steps[0] / 4, np.ones(5))
    assert mem.fast.count == 1 and mem.slow.count == prior.count == 0
    assert not np.array_equal(mem.fast.weights, prior.weights)
    np.testing.assert_array_equal(mem.slow.weights, prior.weights)


def test_frozen_pairs_match_original_differential_equations():
    prior = study.screen.source()[0]['carry']
    probe = table_probe(study.screen.cases(), np.asarray)
    data = study.probes()
    assert len(data[0]) == 24 and sum(map(len, data[0])) == 1205
    assert study.revisit(study.MotorMemory(prior, 'frozen'), data)['paired'] == pytest.approx(probe(prior))


def test_reproduce_context_screen():
    result = study.run()
    saved = study.screen.read(study.ROOT / 'results.json')
    assert result['retention'] and not result['transfer']
    assert len(result['rows']) == 7
    for key in ('table', 'paired', 'first', 'early', 'later'):
        assert result['means'][key] == pytest.approx(saved['means'][key])
    assert all(r['count'] == 60 and r['first']['context']
               == r['first']['frozen'] for r in result['rows'])
