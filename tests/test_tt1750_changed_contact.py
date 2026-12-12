from dataclasses import asdict

import numpy as np

from scripts.experimental import tt1751_changed_audit as C
from scripts.experimental import tt1752_alternating_revisit as V
from scripts.experimental import tt1753_first_rise_factors as F
from scripts.experimental.tt4_transfer_trial import _read

P = C.P


def test_frozen_priors_fresh_releases_and_shift():
    p = P.check()
    old = _read(P.T.PLAN)
    assert p['priors']==old['priors']
    assert p['target']==old['target']
    assert not set(p['seeds']).intersection(old['seeds'])
    assert len(set(p['seeds']))==8
    for key,physics in p['physics'].items():
        assert p['profiles'].count(key)==4
        for k in ('mass','stiffness','damping','friction','armature','gain','strength',
                  'tau_ms','poll_steps','half_play_counts'):
            assert physics[k]!=old['physics'][k]
        for k in ('mean_mps','gust_mps','gust_hz','bearing_deg'):
            assert physics[k]==old['physics'][k]
        assert physics!=asdict(P.S.A.PHYSICS)


def test_native_receipts_commands_and_early_windows():
    report = C.analyze()
    assert report==_read(P.ROOT/'summary.json')
    assert report['first'] is not None
    for r in report['rows']:
        for arm in P.ARMS:
            assert r[arm]['gap_m']>0.
            assert r[arm]['ticks']==P.CAP[arm]
            if arm in ('span_free','original'):
                assert len(r[arm]['consecutive_mm'])>=3
                np.testing.assert_allclose(r[arm]['later_mm'],np.mean(r[arm]['errors_mm'][1:3]))


def test_first_rise_contrasts():
    f = F.analyze()
    assert f==_read(F.ROOT/'summary.json')
    for r in f['rows']:
        np.testing.assert_allclose(r['net'],r['prior_at_wide']+r['wider_at_original'])
        np.testing.assert_allclose(r['net'],r['prior_at_original']+r['wider_at_span'])


def test_alternating_table_revisit():
    z = V.analyze()
    assert z==_read(V.ROOT/'summary.json')
    assert [r['returns'] for r in z['rows']]==[1,1,1,3]
    assert sum(r['table_ticks'] for r in z['rows'])==1081


def test_repeated_releases_wrist_only():
    from scripts.experimental import tt1754_wrist_recheck as W
    result = W.analyze()
    assert result==_read(W.ROOT/'summary.json')
    assert len(result['rows'])==8
    for arm in W.ARMS:
        assert all(r[arm]['rise_mm'] is not None for r in result['rows'])
        np.testing.assert_allclose(np.mean([r[arm]['hybrid_mm'] for r in result['rows']]),
                                   _read(P.ROOT/'summary.json')['first']['mean_mm'][arm])
