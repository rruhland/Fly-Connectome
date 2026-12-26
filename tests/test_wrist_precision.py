"""Check paired observations, transferable precision and the original baseline."""
import json

import numpy as np

from scripts.continual import wrist_precision as wp


def test_precision_changes_without_altering_mean_or_source():
    prior = wp.model.Memory()
    prior.learn(np.arange(9.), 6.)
    original = prior.gram.copy()
    models = wp.initialize(prior)
    for k in ('carry', 'full', 'frozen', 'isotropic', 'third'):
        np.testing.assert_allclose(models[k].fit(), prior.fit(), atol=1.e-12)
    np.testing.assert_allclose(models['isotropic'].gram, np.eye(9) * original.trace() / 9)
    np.testing.assert_allclose(models['third'].gram * 3, original)
    models['full'].learn(np.ones(9), 5.)
    np.testing.assert_array_equal(prior.gram, original)


def test_hidden_centers_do_not_change_forecasts_or_future_lessons():
    r = wp.read(wp.EXTRA / 'mixed-0.json.gz', [])[0]
    stream = wp.model.views(r)
    for pattern, n in enumerate((1, 2, 3)):
        masked, sheet = wp.mask(stream, pattern)
        assert len(sheet) == n
        assert all(t['stamp'] >= .2 for t in sheet)
        keys = {t['stamp'] for t in sheet}
        changed = [(t, read, [0., -1.e6, 100.] if t in keys else mark, w, enc)
                   for t, read, mark, w, enc in stream]
        altered, alternative = wp.mask(changed, pattern)
        assert altered == masked and alternative != sheet
        for row in wp.model.examples(altered)['rows']:
            assert row['anchor'] not in keys
            if row['stamp'] in keys:
                assert row['label'] is None and not row['learn']


def test_replay_retains_original_forecasts_and_assignments():
    panels = wp.run([])
    expected = wp.read(wp.ROOT / 'results.json.gz', [])['panels']
    assert json.loads(json.dumps(panels, default=lambda x: x.tolist())) == expected
    for name, n in [('cap', 24), ('mixed', 48), ('inward', 31)]:
        data = panels[name]
        assert len(data['rows']) + len(data['missing']) == n
        assert len(data['omitted']) == 4
        for r in data['rows']:
            q = r['receipt']
            assert q['absent'] and not q['learn']
            assert q['anchor_read'] < q['read'] and q['hand'] <= q['read']
            assert q['counts']['full'] - q['counts']['carry'] == data['histories'][r['g']]['practice']
            assert not q['counts']['frozen']
