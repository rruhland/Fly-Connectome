import numpy as np

from scripts.experimental import tt323_partial_feedback as study


def test_partial_rate_limit_respects_actual_motion_envelope_without_extrapolation():
    rate=np.array([[-2.,-2.], [2.,2.]])
    accel=np.array([[-18.,-9.], [12.,15.]])
    now=np.array([.7,2.4]); want=np.array([16.,-99.]); actual=study.step_bound(want,now,rate,accel)
    np.testing.assert_allclose(actual, [now[0]+12*study.DT,now[1]-9*study.DT])
    assert actual[1]>2.0


def test_protocol_preserves_all_complete_original_cases_and_fixed_cap():
    p=study.checked()
    assert p['cards']==study.prior.checked()['cards']
    assert len(p['cards'])==4 and p['cap']==study.prior.CAP
    assert len(p['physical_envelope']['sources'])>=8
