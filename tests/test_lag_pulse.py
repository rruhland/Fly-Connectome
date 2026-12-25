import numpy as np
from scripts.continual import lag_pulse as lag


def test_command_end_preserved_at_limit():
    u = np.zeros((35,5))
    u[:,0] = .6
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    start = np.zeros(5)
    tapes = lag.candidates(u,start,limits,np.full(5,.1),21)
    for tape in tapes:
        np.testing.assert_array_equal(tape[:,0],u[:,0])
        np.testing.assert_allclose(tape.sum(0),u.sum(0),atol=1.e-10)
        assert np.max(abs(tape))<=.8
    assert np.max(abs(tapes[1]-u))>.01
    np.testing.assert_allclose(tapes[1]+tapes[2],2*u)


def test_no_lag_or_no_room():
    u = np.zeros((30,5))
    limits = np.array([[.1]*5,[-1.]*5,[1.]*5])
    for encoder,end in [(np.zeros(5),17),(np.ones(5),7)]:
        assert not lag.candidates(u,np.zeros(5),limits,encoder,end).any()
