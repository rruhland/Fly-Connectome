import json

import numpy as np
import pytest
from scripts.continual import blade_learning as learn, fitted_play as play, fitted_play_score as score
from scripts.continual import contact_motion as motion,blade_learning_score as bench


def test_cannot_fit_absent_or_unavailable_observations():
    b = learn.Blade()
    q = np.zeros((25,3))
    points = [[j/30,50.,35.] for j in range(25)]
    assert not b.update(q,points,50) and not b.update(q,[],50)
    assert b.model()==[] and b.updates==0
    with pytest.raises(ValueError):
        b.update(q,points[::-1],50)
    with pytest.raises(ValueError):
        b.update(q,points+[[1.,50.,35.]],50)


def test_displacement_and_velocity_convolution():
    # Check a unit-ramp filter against the independent direct response to
    # changes in the measured velocity for the full duration of its support.
    modes = [(15.,2.1,.45),(37.,6.,.25)]
    u = np.random.default_rng(1275).normal(size=(30,3))
    taps = motion.linear.kernels([play.filter_for(modes)])[0]
    np.testing.assert_allclose(taps,score.velocity(modes),atol=1.e-10)
    z = u@motion.linear.LEVER
    w = np.convolve(z,taps)[:len(u)]*30
    for j in range(len(u)):
        time = j+(np.arange(200)+.5)/200+1/40
        value = np.mean([motion.vibration(u,t,modes) for t in time])
        assert abs(w[j]-value)<.002


def test_first_forecast_uses_setup_only():
    k = 'online'
    r = bench.history(motion.PANELS[k],k,0)[0]
    entries = json.loads((bench.ROOT/'results.json').read_text())['panels'][k]['log']
    b = learn.setup(r['warm'],r['calibration'],r['delay_ms'])
    assert b.updates==1 and 0<sum(m[2] for m in b.model())<=1.00000001
    for name in ('startup','update'):
        np.testing.assert_allclose(entries[0]['models'][name],b.model(),atol=1.e-8)
    assert learn.follow(b,r['trace'],r['delay_ms'])
    np.testing.assert_allclose(entries[1]['models']['update'],b.model(),atol=1.e-8)
    assert entries[1]['models']['startup']==entries[0]['models']['startup']


def test_short_deadline_uses_thirty_intervals_of_history():
    r = score.sim.play.read(play.path(0))[1]
    r['trace'][0]['response'] = score.velocity(r['blade_fit'])
    j = 53
    v = r['trace'][j]['readout']
    assert 0<v['h']<.5
    taps = score.linear.kernels(json.loads(score.linear.FILTERS.read_text()))
    origin = np.array(r['prefix']['origin'][1:4])
    model = score.combined(r['trace'][:j+1],origin,taps,v['h'])
    score.linear.verify(dict(v,aim=v['adjusted']),model)
