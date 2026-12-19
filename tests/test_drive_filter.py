import numpy as np
from scripts.continual import drive_filter as drive, drive_motion as motion

LIMITS = np.array([[.08]*5,[-1.]*5,[1.]*5])


def test_block_switch_order_and_distinct_grid():
    a = list(drive.stream(0,21))
    assert len(a)==21
    assert [s for i,j,s in a if j==0]==[1.,.78,1.22,.78,1.]
    assert [s for i,j,s in drive.stream(1,21) if j==0]==[1.,1.22,.78,1.22,1.]
    assert .78 not in drive.GRID and 1.22 not in drive.GRID


def test_first_action_is_independent_of_hidden_gain():
    tape = np.full((46,5),.3)
    cal = np.zeros(5),np.full(5,.01)
    memory = {'carry':drive.prior()}
    for strength in (.78,1.22):
        a = drive.Attempt('carry',tape,LIMITS,cal,np.zeros(5),memory,strength)
        for i in range(drive.K):
            np.testing.assert_array_equal(a(i,np.zeros(5),None),tape[i])
        np.testing.assert_array_equal(a(drive.K,np.zeros(5),None),strength*tape[drive.K])
        np.testing.assert_array_equal(a.sent[0],tape[drive.K])
        assert a.filter.estimates==[1.]


def test_dynamics_observation_changes_later_actions_without_reference_feedback():
    observer = motion.Filter(LIMITS,None,np.zeros(5),drive.prior())
    z = np.zeros(5)
    for i in range(8):
        sent = observer.act(z,np.full(5,.3))
        z += .8*sent*LIMITS[0]
        assert np.abs(sent).max()<=.8
        assert np.isclose(observer.weights.sum(),1.)
    assert observer.estimates[-1]==.8
    assert np.max(np.abs(z-8*.3*.08))<.001
    np.testing.assert_allclose(observer.refs[4],z)


def test_retest_blocks_finish_on_ordinary_gain():
    from scripts.continual import drive_retest as retest
    for i,n in enumerate([59,63,38,28]):
        entries = list(retest.stream(i,n))
        assert len(entries)==n
        assert entries[-1][2]==1. and entries[3][2]==(.69 if i%2==0 else 1.31)
        assert {z[2] for z in entries}=={.69,1.,1.31}
        for k,(period,pos,_) in enumerate(entries):
            assert (period,pos)==divmod(k,3)
