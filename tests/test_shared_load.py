import numpy as np
from scripts.continual import shared_load as sim, shared_load_score as learner


def test_paired_directions_with_unchanged_first_four_rates():
    x = sim.population()
    i = np.arange(len(x))
    np.testing.assert_array_equal(x[learner.reverse(i)],-x)
    assert len(x)==75
    u = np.random.default_rng(625).uniform(-.8,.8,(46,5))
    u[6] = 0.
    out = sim.apply(u,x)
    np.testing.assert_array_equal(out[0],u)
    np.testing.assert_array_equal(out[:,:4],np.broadcast_to(u[:4],out[:,:4].shape))
    assert not out[:,6].any() and np.abs(out).max()<=.8


def test_original_wins_veto_even_a_popular_intervention():
    y = np.zeros((8,75,5),bool)
    y[0,0] = True
    y[1:,1] = True
    w = np.ones(8)
    assert learner.choose(y,w)==0
    y[:,2] = True
    assert learner.choose(y,w)==2
    y[0,1] = True
    assert learner.choose(y,w) in (1,2)


def test_score_excludes_whole_launch_and_includes_other_failures():
    rows = []
    for uid in (1,1,2,3):
        y = np.zeros((75,5),bool)
        if uid==1:
            y[2] = True
        rows.append(dict(f=[0.]*6,award=y,id=uid,net=True,leg=0))
    out = learner.assess(rows)
    assert out['stats']['shared']['index']==[0,0,2,2]
    assert out['promote'] is None


def test_zero_suffix_only_for_early_termination():
    import pytest
    u = np.ones((2,46,5))*.31
    log = np.pad(u,((0,0),(0,26),(0,0)))
    log[0,42:] = 0.
    assert sim.check_rates(u,log)==[42,72]
    log[0,20,3] = 0.
    with pytest.raises(AssertionError):
        sim.check_rates(u,log)
