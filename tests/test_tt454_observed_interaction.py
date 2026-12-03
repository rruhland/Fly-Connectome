import numpy as np

from scripts.experimental import tt454_observed_interaction as t
from scripts.experimental.tt_rally_credit import rally_outcomes


def test_legal_return_without_far_answer_preserves_full_reward():
    seq=[dict(kind='legal_return',side=1),dict(kind='legal_return',side=-1),
         dict(kind='legal_return',side=1),dict(kind='point',winner=1)]
    x=rally_outcomes(seq)[0]
    assert x['legal'] and x['won_on_return'] and not x['powered'] and x['reward']==1.
    assert rally_outcomes(seq[:1])==[]


def test_public_missing_departure_stays_masked():
    x=np.array([[.12,-.82-.07*i,1.,.01,-4.2,1.] for i in range(6)])
    y,o=t.optical_out((np.arange(len(x)),x),0,6,True)
    assert o['status']=='insufficient_visibility'
    assert np.isnan(y).all()


def test_physical_use_requires_counterfactual_not_only_factual_fit():
    p=t.protocol();r=t._read(t.ROOT/'results.json')
    assert t._hash(t.PLAN)==r['protocol'] and t._hash(t.MODEL)==r['model']
    assert not r['enable_physical']
    assert r['signed']['both']['n']==39 and r['signed']['both']['flips']==7
    assert r['signed']['both']['rolled_correct']==4
    assert r['powered_secondary']['both']['flips']==6
    assert all(z['id']!=15627 for z in r['all_measured_pairs'])
    assert all(z['paid'] and 'missing' in z['rolled'] for z in r['tt453_separate'])
