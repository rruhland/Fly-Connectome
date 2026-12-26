import numpy as np
from scripts.continual.smooth_revisit import smooth


def test_step_filter_matches_constrained_cost():
    # Independent time-domain step response and feasible perturbations.
    w = np.array([0.,.06,.18,.24,.27,.19,.10,-.04])
    f = smooth(w)
    assert abs(f.sum()*w.sum()-1)<1.e-12
    def cost(v):
        step = np.ones(len(w)+len(v)-1)
        sent = np.convolve(step,v)[:len(step)]
        reached = np.convolve(sent,w)[:len(step)]
        jerk = np.diff(np.r_[0.,0.,0.,sent],n=3)
        return np.square(reached-(np.arange(len(step))>=7)).sum()+.1*jerk@jerk
    for i in range(14):
        d = np.zeros(15)
        d[i],d[i+1] = .01,-.01
        assert min(cost(f+d),cost(f-d))>cost(f)


def test_delayed_response_advances_reference():
    now = smooth([1.,0.,0.,0.,0.,0.,0.,0.])
    late = smooth([0.,0.,0.,1.,0.,0.,0.,0.])
    assert np.argmax(now)==7
    assert np.argmax(late)==4
