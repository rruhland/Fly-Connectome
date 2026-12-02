import numpy as np

from scripts.experimental import tt321_relative_feedback as s


def test_relative_effect_coordinates_do_not_encode_a_court_yaw():
    r=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    v=np.array([.39,-3.1,.62]); effect=np.array([.23,5.2,1.1]); f=s.frame(v)
    np.testing.assert_allclose(f.T@f,np.eye(3),atol=1e-12)
    np.testing.assert_allclose(s.frame(r@v).T@(r@effect),f.T@effect,atol=1e-12)
    np.testing.assert_allclose(s.context(r@v),s.context(v),atol=1e-12)


def test_all_wide_roles_audited_and_held_launches_never_fit_the_actions():
    p=s.checked(); f=s._read(s.DAT); r=f['support']; ev=s._read(s.evidence.EVIDENCE)['total']
    held=set(r['held_releases']); train=set(r['train_releases'])
    assert train.isdisjoint(held|{c['card']['id'] for c in p['cards']})
    assert ev['points']==95 and ev['actual_legal_offers']==706
    assert ev['miss_with_any_search']==ev['untouched']+ev['touched_fault']==82
    assert ev['miss_with_no_strong_anywhere']==75
