import numpy as np
import pytest

from scripts.experimental import tt544_flight_restoration as pilot, tt544_direct_inverse as inverse
from scripts.experimental.tt4_transfer_trial import _read


def test_frozen_authority_closes_the_inverse_gate():
    plan=pilot.check()
    result=_read(pilot.ROOT/'authority.json')
    assert len({c['id'] for c in plan['cases']})==len(plan['cases'])
    assert result['n']==10 and not result['advance']
    assert result['rank_authority']==0
    assert not inverse.WEIGHTS.exists()
    with pytest.raises(ValueError,match='did not qualify'):
        inverse.solve()


def test_direct_head_behaves_as_zero_weighted_stock_extension_at_zero():
    w=np.zeros((2,pilot.D))
    outcome=inverse.direct(w,np.array([.1,-1.28,1.0,.8,-3.2,.2]),
                          np.zeros(6),np.zeros(6),np.zeros(6))
    assert np.array_equal(outcome,np.zeros(2))


def test_branch_controls_share_actual_public_initial_state():
    p=pilot.check()
    for c in p['cases']:
        f=pilot.ROOT/f"case-{c['index']:02d}.json.gz"
        if c['role']=='natural':
            assert not f.exists()
            continue
        d=_read(f)
        assert d['status']=='resolved'
        controls=list(d['options'].values())
        a=controls[0]
        assert all(x['incoming']==a['incoming'] for x in controls)
        assert all(all(x['at'][k]==a['at'][k] for k in ('t','q','ref','x','age')) for x in controls)
