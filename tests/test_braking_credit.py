import numpy as np
from scripts.continual import braking_credit as job,braking_credit_score as score


def test_clipped_acceleration_returns_to_same_reference():
    tape = np.zeros((14,5))
    tape[5] = .75
    lim = np.array([[1.]*5,[-9.]*5,[9.]*5])
    a = job.Actor(tape,job.population()[1],lim)
    ref = np.zeros(5)
    sent = []
    for t,u in enumerate(tape):
        cmd = a(t,np.ones(5)*(t>=5),ref)
        np.testing.assert_array_equal(cmd[1:],u[1:])
        sent.append(cmd)
        ref = ref+cmd
    assert sent[5][0]==.8 and sent[6][0]>0
    np.testing.assert_allclose(ref,tape.sum(0))


def test_single_law_must_survive_both_shifts():
    a = dict(game=14,awards=[[0,0,0],[1,0,1],[1,1,0]])
    b = dict(game=2,awards=[[0,0,0],[1,1,1],[0,0,0]])
    assert not score.support([a]+[b]*5)[1]
    assert score.support([dict(b,game=14)]+[b]*4)[1]


def test_credit_counts_harm_even_when_unchanged_already_wins():
    row = dict(awards=[[1,0,0],[1,0,0],[0,0,0],[0,0,0],[0,0,0]])
    d = score.stats([row])
    assert d['directional_losses']==d['both_harm']==1
    assert d['branches']==5 and not d['saves']
