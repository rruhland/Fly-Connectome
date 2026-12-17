import numpy as np
from scripts.continual import pulse_feedback as motor,pulse_score as audit


def test_finite_response_and_online_fit():
    rng = np.random.default_rng(416)
    u = rng.normal(size=(18,5))
    stride = np.full(5,.086)
    y = np.pad(u,((2,0),(0,0)))[:len(u)]
    q = np.vstack((np.zeros(5),np.cumsum(stride*y,axis=0)))
    g = motor.fit(q,u,stride)
    np.testing.assert_allclose(g,np.eye(motor.K)[2],atol=.002)
    m = motor.Experience()
    for x,out in zip(motor.history(u),y,strict=True):
        m.update(x,out)
    np.testing.assert_allclose(m.filter(),g,atol=1.e-12)
    assert abs(g.sum()-1.)<1e-12


def test_readout_is_a_regression_on_first_action():
    g = np.array([0.,.2,.6,.2,0.,0.,0.,0.,0.])
    w = motor.readout(g)
    # Explicitly measure the effect of each impulse on final position and speed.
    h = 6
    obs = []
    for action in np.eye(h):
        response = np.convolve(action,g)[:h]
        obs.append([response.sum(),response[-1]])
    x = np.array(obs)
    c = .9**abs(np.subtract.outer(np.arange(h),np.arange(h)))
    expected = np.linalg.solve(x.T@c@x+.002*np.eye(2),x.T@c[:,0])
    np.testing.assert_allclose(w[h-1,:2],expected)
    np.testing.assert_allclose(w[h-1,2:],0.,atol=1.e-12)


def test_quantized_targets_stay_in_limits():
    ref = np.array([-.999,1.,0.,.333,.5])
    limits = np.tile([.086,-1.,1.],(5,1)).T
    commands = motor.quantize(ref,limits,np.tile([-.8,.8,1.,-2.,.45],(20,1)))
    targets = ref+np.cumsum(commands*limits[0],axis=0)
    assert abs(commands).max()<=.8 and abs(targets).max()<=1.
    np.testing.assert_allclose(targets,motor.sensor.encoder(targets),atol=1e-12)


def test_all_criteria_match_saved_scores():
    d = audit._read(audit.ROOT/'results.json')
    assert d['decision']==audit.assess(d['groups'])
    for group in d['groups'].values():
        for r in group.values():
            assert r['legal']-group['cold']['legal']==len(r['saves'])-len(r['lost'])
            assert r['stable']<=r['legal']<=r['hit']
