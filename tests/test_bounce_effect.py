import numpy as np
from scripts.continual.bounce_effect import features, Consequence


def test_target_respects_travel_and_action_order():
    steps = np.zeros((2,3,5))
    steps[:,0] = .8
    steps[1,1] = -.2
    limits = np.tile([[.1],[-.05],[.05]],(1,5))
    x,y = features(np.zeros(5),np.zeros(5),steps,limits)
    np.testing.assert_allclose(y[0],.05)
    np.testing.assert_allclose(y[1],.03)
    model = Consequence()
    assert not model.predict(x).any()
    model.learn(x,y)
    pred = model.predict(x)
    a = x[:,0,:]
    expected = a @ np.linalg.solve(a.T@a+.15*np.eye(16),a.T@y[:,0])
    np.testing.assert_allclose(pred[:,0],expected)
    assert np.mean(abs(pred-y)) < np.mean(abs(y))
    frozen = Consequence(model.weights())
    before = frozen.predict(x)
    model.learn(x,y*0)
    np.testing.assert_equal(before,frozen.predict(x))
