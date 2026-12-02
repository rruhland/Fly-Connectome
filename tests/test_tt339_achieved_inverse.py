import numpy as np

from scripts.experimental import tt339_achieved_inverse as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_public_streams_are_release_disjoint_and_public_dimensions_only():
    p=t.checked()
    train={q['id'] for q in p['train']}
    held={q['id'] for q in p['held']}
    assert len(train)==21 and len(held)==8 and not train.intersection(held)
    for c in p['held']:
        d=t.streams(c)
        assert d['q'].shape[1]==6 and d['x'].shape[1]==6
        assert c['tick'] in t.endpoint_choices(d)
        assert all(side in (-1,1) for side,_ in d['score_messages'])


def test_exact_achieved_goal_proof_and_frozen_compared_roles():
    result=_read(t.ENDPOINT); p=t.checked()
    assert result['fit']==_hash(t.FIT) and result['plan']==_hash(t.PLAN) and result['complete']
    assert [q['id'] for q in result['rows']]==[q['id'] for q in p['held']]
    assert len(result['training'])==len(p['train'])
    with np.load(t.FIT) as fitter:
        for role in ('all','paid'):
            assert fitter[role].shape[1]==5 and np.isfinite(fitter[role]).all()
    assert sum(q['moving']-q['public_paid'] for q in result['training'])>0
    for q in result['rows']:
        rows=q['roles']; assert set(rows)==set(t.ROLES)|{'recorded'}
        assert rows['recorded']['axis_rms_rad']<1e-10
        assert rows['recorded']['axis_rms_rate_rad_s']<1e-8
        assert all(rows[k]['requested_q']==rows['recorded']['requested_q'] and rows[k]['requested_dq']==rows['recorded']['requested_dq'] for k in t.ROLES)
