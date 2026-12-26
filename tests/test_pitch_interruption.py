"""Cross-check the recorded pitch contribution and the active prefix."""
import sys
import numpy as np
import pytest


def modules():
    sys.setrecursionlimit(max(6000,sys.getrecursionlimit()))
    from scripts.continual import pitch_interruption as trial, pitch_interruption_score as score
    return trial,score


def test_moments_match_stream_and_unobserved_action():
    trial,score = modules()
    random = np.random.default_rng(817)
    tape = [(i,u,q if i else np.zeros(3)) for i,(u,q) in enumerate(random.normal(size=(39,2,3)))]
    scale = np.array([.3,1.,.5])
    a,n = trial.moments(tape,scale)
    b,m = score.slow(tape,scale)
    assert n==m==3*sum(max(0,len(tape)-h) for h in range(1,trial.H+1))
    np.testing.assert_allclose(a,b,atol=1.e-10)
    np.testing.assert_allclose(trial.moments([(t,-u,-q) for t,u,q in tape],2*scale)[0],a/4)
    i,u,q = tape[-1]
    tape[-1] = i,1000*u,q
    np.testing.assert_array_equal(trial.moments(tape,scale)[0],a)
    with pytest.raises(ValueError):
        trial.moments(tape[::-1],scale)
    with pytest.raises(ValueError):
        trial.moments(tape,0.)


def test_same_prefix_and_completed_games_in_verified_records():
    trial,score = modules()
    control,_ = score.proof(trial.ROOT,0,'carry',set())
    for i,role in enumerate(trial.ROLES):
        games,_ = score.proof(trial.ROOT,i,role,set())
        score.check_prefix(games,control)
        assert len(games[trial.PREFIX:])==6
        assert games[trial.PREFIX]['history']>control[trial.PREFIX-1]['history']
