import numpy as np
from scripts.continual import impulse_direction as core,impulse_direction_score as score
from scripts.experimental import tt1065_rotary_transfer as body


def test_credit_invariant_to_face_reversal():
    model = core.Alignment()
    arm = body.Arm()
    q = np.array([.1,-.5,-.48,.97,-.73])
    shifted = arm.pose(q+[0,0,0,0,.13])[0,3:]
    model.observe(arm,q,np.zeros(3),shifted)
    model.observe(arm,q,np.zeros(3),-shifted)
    model.observe(arm,q,np.zeros(3),np.full(3,np.nan))
    assert model.count==2
    np.testing.assert_allclose(model.angle(),.13,atol=1e-5)


def test_no_credit_for_missing_first_flight():
    r = dict(trial=dict(events=[dict(kind='bounce',index=2)]),proof=dict(verified=[[2,123]]))
    assert score.result(r)==dict(error=180.,correct=False,angle=None)


def test_native_rates_and_verification():
    assert score.report()==score._read(score.ROOT/'results.json')
