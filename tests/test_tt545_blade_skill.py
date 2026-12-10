import numpy as np
import pytest

from scripts.experimental import tt545_blade_skill as s,tt545_receipt_transfer as r


def test_fixed_effort_bound():
    direction=np.array([2.,-1.,3.,6.,0.])
    a=s.budget(direction)
    assert np.linalg.norm(a)==pytest.approx(s.EFFORT)
    assert np.array_equal(s.budget(np.zeros(5)),np.zeros(5))


def test_held_bodies_do_not_authorize_natural_ball_trials():
    x=s._read(s.OUT)
    assert x['complete']==4 and not x['go_to_play']
    assert x['metrics']['decoupled']['two_axes']==0
    with pytest.raises(ValueError,match='qualification did not pass'):
        r.seal()
    assert not r.PLAN.exists()


def test_matching_body_window_physical_initial_states():
    p=s.check()
    for c in p['roots']:
        if c['role']!='authority':continue
        d=s._read(s.ROOT/f"held-body-{c['index']:02d}.json.gz")
        base=d['baseline'][0]
        assert d['status']=='resolved'
        assert len(d['courses'])==8
        for t in d['courses']:
            assert all(base[k]==t['rows'][0][k] for k in ('t','q','ref','x','pose_now'))
