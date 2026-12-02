from unittest.mock import patch

import numpy as np

from scripts.experimental import tt337_synergy_candidates as lab


def test_continuous_zero_and_smooth_low_rank_family():
    base=np.arange(lab.H*6,dtype=float).reshape(lab.H,6)*.001
    modes=np.eye(5)[:2]
    altered,info=lab.family(base,modes)
    assert len(info)==len(altered)==9
    assert np.array_equal(altered[0],base)
    assert np.all(altered[:,:,5]==base[:,5])
    assert np.allclose(altered[1]-base,-(altered[2]-base))
    with patch.object(lab,'AMPLITUDE',0.):
        zero,_=lab.family(base,modes)
    assert np.all(zero==base)


def test_clean_public_donors_and_actual_native_control_parity():
    p=lab._read(lab.PLAN); r=lab._read(lab.RESULT)
    assert r['protocol_sha256']==lab._hash(lab.PLAN)
    assert r['basis_sha256']==lab._hash(lab.BASIS)
    assert set(d['id'] for d in p['donors']).isdisjoint(
        {a[0] for a in p['sibling_docket']+p['reserved_untouched']}|{c['id'] for c in p['cases']})
    assert all('optical_last_inward_tick' in d and 'hit' not in d for d in p['donors'])
    assert all(c['actual_signed_stock_command_prefix_exact'] and c['actual_stock_event_prefix_exact'] for c in r['cases'])
    assert all(c['fork'] is None for c in r['cases'])
    assert [c['powered'] for c in r['cases']]==[False,False,True]
    assert not r['admission']
