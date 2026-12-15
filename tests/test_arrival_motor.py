import numpy as np
from scripts.continual.arrival_motor import Motor


def test_clock_write_is_once_per_arrival_and_separate_from_motion():
    players = [Motor(online=x) for x in (True,False)]
    x = [.05,.12,1.28,-.2,-4.,-.9]
    q = np.array([0.,-1.4,-1.3,1.28,-.6,0.])
    results = [m.choose(x,q,q) for m in players]
    np.testing.assert_array_equal(results[0][0],results[1][0])
    assert results[0][0].shape==(46,5)
    assert abs(results[0][0]).max()<=.8
    rising = [0.,-1.35,.91,0.,-3.,.8]
    for m in players:
        assert not m.observe(None)
        assert m.observe(rising)
        assert not m.observe(rising)
    assert [m.observer.n for m in players]==[104,103]
    assert np.any(players[0].observer.coef!=players[1].observer.coef)


def test_no_label_after_reversal_outbound():
    m = Motor()
    q = np.zeros(6)
    m.choose([0.,.1,1.25,.1,-4.,-.75],q,q)
    assert not m.observe([0.,-1.29,1.,0.,2.,.1])
    assert not m.observe([0.,-1.36,.9,0.,-3.,.7])
    assert m.observer.n==103


def test_both_streams_match_native_saved_actions():
    from scripts.continual.arrival_export import verify
    rows,_ = verify(set())
    assert len(rows)==114 and max(r['replay_error'] for r in rows)<1.e-10
