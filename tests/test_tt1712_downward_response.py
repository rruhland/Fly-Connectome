from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.experimental import tt1713_downward_audit as C
from scripts.experimental.tt4_transfer_trial import _read

T = C.T
F = T.F


def test_public_optical_prior_and_independent_evaluator():
    out = F.estimates()
    assert out==_read(F.ROOT/'summary.json') and out['accepted']==10
    audit = F.audit(out)
    assert audit==_read(F.ROOT/'audit.json')
    assert audit['median_error']['split'] < audit['median_error']['span']
    for row in out['rows']:
        z = _read(Path(row['source']))
        assert z['cue']<z['reopen']
        assert row['fit']==F.measure(z['history'],z['stride'])
        assert row['fit']['pre']>=4 and row['fit']['post']>=4
        assert z['hardware']['blade_grip_m']>.0025


def test_no_event_input_to_response():
    public = F._read

    def sensor_only(f):
        z = public(f)
        if f.suffix=='.gz':
            return {k:z[k] for k in ('history','stride')}
        if f==F.D.ROOT/'summary.json':
            for row in z['rows']:
                del row['physical']
        return z

    with patch.object(F,'_read',sensor_only):
        rebuilt = F.estimates()
    assert rebuilt==_read(F.ROOT/'summary.json')


def test_native_receipts_and_rebuilt_commands():
    result = C.analyze()
    assert result==_read(T.ROOT/'summary.json')
    assert len(result['rows'])==8
    for r in result['rows']:
        for a,(_,floor) in T.ARMS.items():
            assert r[a]['rise_mm']>0 and r[a]['requests']
            for raw,applied in r[a]['requests']:
                assert applied==np.clip(raw,floor,.38)


def test_launch_accounting_uses_verified_sources():
    from scripts.experimental import tt1714_launch_accounting as L
    out = L.analyze()
    assert out==_read(L.ROOT/'summary.json')
    assert len(out['rows'])==40
    for r in out['rows']:
        np.testing.assert_allclose(r['incoming']+r['bound']+r['residual'],r['excess'],atol=1.e-10)
