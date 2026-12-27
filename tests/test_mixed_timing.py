import json

import numpy as np
import pytest

from scripts.continual import mixed_timing as run, mixed_timing_score as audit


def test_switches_have_fixed_static_gain_and_restore_namespace():
    before = run.base.curves
    with run.config():
        assert run.base.FIRST == run.FIRST
        for g in range(4):
            curves = np.asarray(run.base.curves(g))
            assert curves.shape == (2, 3, 9)
            np.testing.assert_array_equal(curves[:, :, -1], 1.)
            assert (curves[g//2, :, 1].mean() < curves[1-g//2, :, 1].mean())
    assert run.base.curves is before and run.base.FIRST != run.FIRST


@pytest.mark.parametrize('g', range(4))
def test_freeze_only_the_preparation_delay_channel(g):
    checks = json.loads((run.ROOT/f'check-{g}.json').read_bytes())
    first = None
    for k in ('start', 'both'):
        rows = audit.read(run.path(g, k))
        assert len(rows) == 7
        audit.study.audit(rows, 'adapt')
        proof = checks['proof'][k]
        assert proof['encoder_updates'] > 0
        if first is None:
            first = rows[0]['trace']
        assert rows[0]['trace'] == first
        assert not any(t['started'] for t in rows[-1]['trace'])
        assert (np.ptp(proof['evidence']) == 0.) == (k == 'start')
        for r, s in zip(rows, proof['evidence'], strict=True):
            assert s == pytest.approx(audit.replay.response(rows[0] if k == 'start' else r))
            for t in r['trace']:
                if 'clockEvidence' in t:
                    assert t['clockEvidence'][0] == pytest.approx(s)
