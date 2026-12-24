import json
import subprocess

import numpy as np

from scripts.continual import borrowed_motion as study, movement_difference as diff


def test_identical_issued_movements_cancel():
    u = np.arange(24).reshape(8, 3)*.01
    q = np.vstack([np.zeros(3), u])
    errors = diff.errors({'first': diff.base.INITIAL}, q-q, u-u, [1, 2, 3])
    assert errors['first']['angle'] == errors['first']['lift'] == 0


def test_paired_forecasts_use_past_only():
    d = diff.audit.load(diff.ROOT/'results.json', set())
    assert d['missed'] == [90209, 90211]
    assert [r['previous'] for r in d['rows']] == list(range(10))
    assert not diff.grade(d['rows'])['passed']
    for r in d['rows']:
        v = np.diff(r['measured'], axis=0)
        for m in r['scores'].values():
            np.testing.assert_allclose(np.mean(abs((v-m['prediction'])@d['lever']))*30, m['lift'])


def test_reissue_and_recompute_transfer():
    saved = study.audit.load(study.ROOT/'results.json', set())
    d = study.base.sim.play.read(study.ROOT/'predictions.json.gz')
    data = json.loads(subprocess.check_output(['node', str(study.SCRIPT)], input=json.dumps(d['jobs']).encode()))
    assert data == d['data']
    for body in data:
        for run in body:
            assert np.abs(run['u']).max() < 3
            assert abs(np.diff(run['u'], axis=0, prepend=0.)).max() <= 8*study.table.TICK
    records = study.evaluate(data, d['lever'])
    assert records == d['records']
    result = study.grade(records)
    assert result['scores'] == saved['scores']
    for k in ('limited', 'curve'):
        assert result['checks'][k] == dict(body=True, selection=True, source=False)
    assert not result['checks']['delayed']['selection']
