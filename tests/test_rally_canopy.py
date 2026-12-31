import json

import numpy as np
import pytest

from scripts.continual import rally_canopy_live as live
from scripts.continual import rally_canopy_score as audit
from scripts.continual import rally_canopy_transfer as transfer


def setup_live():
    limits = np.asarray(audit.read(audit.study.CUTS)['limits'])
    ready = np.array([0., -1.69, -1.6, 1.5, -.7])
    model = live.load()
    return live.High(model, ready, ready, np.zeros(5), limits, [.13, 1.24])


def test_early_and_cue_order():
    assert not live.use(None)
    assert not live.use([0., 1.16])
    assert live.use([0., 1.17])
    actor = setup_live()
    with pytest.raises(ValueError):
        actor.command(None, np.zeros(5))
    for i in range(10):
        actor.prepare(i == 5, None)
    assert actor.arm.credit == 5
    assert actor.arm.first is None
    assert actor.cue([.2, 1., .5]) == 'high_rejoin'
    with pytest.raises(ValueError):
        actor.prepare(False, None)
    with pytest.raises(ValueError):
        actor.cue([.2, 1., .5])


def test_ordinary_rejoin_needs_only_next_rate():
    a, b = setup_live(), setup_live()
    for i in range(12):
        a.prepare(i == 6, None)
        b.prepare(i == 6, None)
    f = [.1, 1.03, .4]
    assert a.cue(f) == b.cue(f) == 'high_rejoin'
    zeros = np.zeros((46, 5))
    changed = zeros.copy()
    changed[4:8] += .23
    u = np.array([a.command(None, step) for step in zeros])
    v = np.array([b.command(None, step) for step in changed])
    np.testing.assert_array_equal(u[:4], v[:4])
    assert not np.array_equal(u[4:8], v[4:8])
    np.testing.assert_allclose(a.gap, np.zeros(5), atol=1.e-10)
    np.testing.assert_allclose(b.gap, np.zeros(5), atol=1.e-10)


def test_saving_preserves_fit_without_eval_histories():
    incoming, model = live.load()
    actual = live.fit.parameters()
    for block, wanted in zip(model[:2], actual[:2], strict=True):
        np.testing.assert_array_equal(block[0], wanted[0])
        np.testing.assert_array_equal(block[1], wanted[1][:, :12])
    np.testing.assert_array_equal(model[-1], actual[-1])
    assert all('camera-914' not in key and 'transfer.json.gz' not in key
               for key in json.loads(live.INDEX.read_bytes())['pins'])
    assert incoming[0].shape[1] == 10 and incoming[1].shape[1] == 7


def test_locked_comparison_used_all_followups():
    assert transfer.required()
    data = json.loads(audit.REPORT.read_bytes())
    assert audit.pins(data['pins']) == data['pins']
    for name, n, count in [('initial', 159, 4), ('calibrated', 159, 5), ('transfer', 113, 7)]:
        record = data['records'][name]
        assert record['proof']['sequences'] == count*n
        for label, score in record['scores'].items():
            assert score['n'] == n
            assert score['legal'][0] == record['scores']['base']['legal'][0]+score['gains']-score['displaced']
            assert len(score['axes']['measured']['jerk']) == 5
            assert sum(x['n'] for x in score['routes'].values()) == (
                record['proof']['streamed'] if name != 'initial' else 45)
