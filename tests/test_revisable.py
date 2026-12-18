import numpy as np
from scripts.continual import body_revision as live,late_axis as axes,effect_cloud as teacher


def test_axis_clock_amplitude_and_clipping():
    stride = np.full(5,.05)
    u = np.zeros((46,5))
    bank = axes.perturb(u,25.,stride)
    assert not bank[:,:11].any()
    np.testing.assert_allclose(bank[2,:,0].sum()*.05,.09)
    np.testing.assert_allclose(bank[-1,:,4].sum()*.05,.045)
    for i in range(20):
        z = teacher.DESIGN[i+1][None]
        v = teacher.movement(u,25.,stride,z)
        np.testing.assert_allclose(v[1],bank[i+1])
    assert abs(axes.perturb(u+.79,25.,stride)).max()<=.8


def test_combination_cannot_change_the_factual_prefix():
    u = np.random.default_rng(100).uniform(-.8,.8,(46,5))
    out = teacher.movement(u,27.,np.full(5,.085),np.ones((3,10)))
    np.testing.assert_array_equal(out[0],u)
    assert (out[:,:13]==u[:13]).all() and abs(out).max()<=.8


def test_only_labels_of_training_neighbors_contribute():
    # The solver may use measured physical effects of probes, never their award.
    v = dict(hit=True,side=1,stable=True,position=[.1,-1.6,1.1],exit=[.1,3.,2.5],radial=.02)
    anchors = [(k,v) for k in range(1,10)]
    group = [dict(v,radial=.04+i*.001) for i in range(21)]
    expected = teacher.solve(group,anchors,0)
    np.testing.assert_array_equal(teacher.solve([dict(g,side=0,stable=False) for g in group],anchors,0),expected)
    np.testing.assert_array_equal(teacher.solve(group,anchors+[(0,dict(v,exit=[0.,99.,-30.]))],0),expected)
    assert np.linalg.norm(expected[0])>0.
    assert not teacher.solve([dict(hit=False)]*21,anchors,0).any()


def test_sensor_revision_cannot_see_changed_future():
    f = [0,1,25/60,0,-3,-.2]
    obs = [[False,[0,1,2,3,4,5],[0.]*5,[0.]*5] for i in range(30)]
    r = dict(clock=25.,choice=dict(f=f,key=1))
    u = np.zeros((46,5))
    limits = np.stack([np.full(5,.05),np.full(5,-1.),np.ones(5)])
    x = live.features(r,u,obs,0,limits)
    obs[12][1] = None
    obs[12][2] = [99.]*5
    for a,b in zip(x,live.features(r,u,obs,0,limits)):
        np.testing.assert_array_equal(a,b)
    obs[11][2] = [.05]*5
    cue,sense = live.features(r,u,obs,0,limits)
    np.testing.assert_array_equal(cue,x[0])
    assert not np.array_equal(sense,x[1])
