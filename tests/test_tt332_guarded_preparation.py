import numpy as np

from scripts.experimental import tt332_guarded_preparation as g


def test_preserve_stock_rail_and_keep_recoverable_reference_for_free_axis():
    ref=np.array([0.,0.]);step=np.array([.1,.1]);lo=np.array([-1.,-1.]);hi=-lo
    stock=np.array([-.8,.60]);des=np.array([-.045,.080]); allowed,shadow=g.safe_reference(ref,ref,stock,des,step,lo,hi)
    np.testing.assert_allclose(allowed,[-.08,.08]);np.testing.assert_allclose(shadow,[-.08,.06])


def test_unjoinable_changed_stock_intent_does_not_force_a_nonstock_correction():
    ref=np.array([0.]);step=np.array([.1]);stock=np.array([-.15]); d=np.array([.04])
    allowed,_=g.safe_reference(ref,np.array([.55]),stock,d,step,np.array([-1.]),np.array([1.]))
    np.testing.assert_allclose(allowed,[-.015])


def test_stage_matched_to_specific_stock_baseline_before_holding_out_new_points():
    p=g.seal()
    assert [q['id'] for q in p['rows']]==[8751,4083,11066]
    assert [q['before']['answered'] for q in p['rows']]==[False,False,True]
    assert not ({q['id'] for q in p['rows']} & {c['id'] for c in g.reserved.seal()['assessment']})
