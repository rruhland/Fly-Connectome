import numpy as np
from scripts.continual import opening_angle_score as grade,opening_angle as model


def test_missing_observation_is_skipped_and_signed_turn_moves_inward():
    m = model.Heading()
    x = np.array([1.,0.,0.,0.,0.])
    m.observe(x,0,np.nan)
    assert m.read(x)==(0.,0)
    for sign in (-1,0,1):
        m.observe(x,sign,.7+.25*sign)
    assert m.read(x)[1]==-1


def test_frozen_action_is_invariant_to_future_packets_and_labels():
    rng = np.random.default_rng(128)
    x = rng.normal(size=(18,5))
    d = dict(launch=np.arange(18),wide=np.zeros(18,int),heading=rng.normal(size=(18,5)),
             outcome=rng.random((18,3,5))<.6)
    def fit():
        return grade.attempt(d,x,np.arange(9),np.arange(9,18),'online')
    before = fit()
    d['heading'][12:] *= -1
    d['outcome'][12:] = ~d['outcome'][12:]
    assert before['actions'][:4]==fit()['actions'][:4]


def test_all_opening_awards_and_controls():
    r = grade.report()
    assert not r['advance'] and not r['online']
    assert r['total']['wide']==r['total']['online']==r['total']['local']==69
