import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.continual import precision_return as job, precision_return_score as score


def test_matched_initial_predictions_and_precision_amount():
    source = job.source
    initial = json.loads(gzip.decompress(source.table.ORIGINAL.read_bytes()))
    state = json.loads(gzip.decompress(source.STATE.read_bytes()))
    fit = job.priors(state, initial)
    c, gram, rhs = fit['baseline']
    for k in job.ROLES:
        a, g, b = fit[k]
        np.testing.assert_array_equal(c, a)
        np.testing.assert_allclose(np.linalg.solve(g, b[..., None])[..., 0], c, atol=1e-10)
        if k == 'frozen':
            np.testing.assert_array_equal(g, gram)
            np.testing.assert_array_equal(b, rhs)
        elif k != 'baseline':
            np.testing.assert_allclose(np.trace(g-gram, axis1=1, axis2=2), state['trace'])
    assert not np.allclose(fit['precision'][1], fit['uniform'][1])


def test_first_action_history_and_decision():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    for p, h in r['pins'].items():
        assert sha256(Path(p).read_bytes()).hexdigest() == h
    decision = score.assess(r)
    assert decision == dict(tests=r['tests'], passed=r['passed'])
    for role in job.ROLES:
        assert r['first'][role] == r['first']['baseline']
        hist = r['summary'][role]['histories']
        assert len(hist) == job.N
        assert all(h == 0 if role == 'frozen' else h > prev
                   for prev, h in zip([0]+hist[:-1], hist, strict=True))
    assert set(r['contrasts']) == {'uniform', 'baseline', 'frozen'}
    r['position']['precision']['reversals'] = r['position']['baseline']['reversals'] + 3
    assert not score.assess(r)['passed']
    assert not score.assess(r)['tests']['precision']['reversals']


def test_early_recovery_in_fixed_window():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    for i, role in enumerate(job.ROLES):
        d = json.loads(gzip.decompress((job.ROOT/role/f'live-{i}.json.gz').read_bytes()))
        assert score.openings(d['games']) == r['openings'][role]
        shorter = score.openings(d['games'], 29)
        assert min(x['recovery'] for x in shorter) >= 29
        assert score.previous.prior.aggregate(shorter, 'position') == r['before_recovery'][role]
    for field in ('position', 'before_recovery'):
        assert r[field]['precision']['reversals'] > r[field]['baseline']['reversals'] + 2
