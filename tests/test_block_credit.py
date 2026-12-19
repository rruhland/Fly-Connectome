import numpy as np
from scripts.continual import block_credit as job, block_credit_score as score


def test_ambiguous_wins_and_uninformative_pairs_do_not_move():
    assert [job.label(y) for y in [(0,1,0),(0,0,1),(0,1,1),(1,0,1),(0,0,0)]]==[1,-1,0,0,0]
    base = np.array([.8,-.7,.2])
    change = job.proposal(base,-base)
    np.testing.assert_allclose(change,[0.,.1,-.4])
    assert max(abs(base+change))<=.8 and max(abs(base-change))<=.8


def test_feedback_is_read_when_entering_each_learned_block():
    key = np.zeros(7)
    key[2] = 20/60
    tape = np.zeros((28,5))
    rows = [dict(x=np.r_[key/job.SCALE,np.full(5,s)],probe=np.ones((4,5))*.2,
                 legal=(0,s>0,s<0)) for s in [-1.,1.]]
    bank = job.Memory(rows,0)
    def play(role):
        a = job.Actor(key,tape,[bank,bank],role)
        return np.array([a(i,np.full(5,.06 if i==16 else -.06),np.zeros(5)) for i in range(28)])
    y = play('trained')
    assert not y[:12].any() and not y[20:].any()
    assert np.all(y[12:16]<0.) and np.all(y[16:20]>0.)
    np.testing.assert_array_equal(-y,play('reverse'))
    assert not play('mean').any()


def test_opening_cost_or_no_stability_gain_stops_promotion():
    def row(leg,y):
        return dict(leg=leg,awards=[[bool(v)]*3 for v in y])
    rows = [row(0,[1]*5),row(1,[0,1,0,0,0])]
    d = score.describe(rows)
    assert score.passed([d,d])
    rows[1]['awards'][1][-1] = False
    assert not score.passed([d,score.describe(rows)])
    rows.append(row(0,[1,0,1,1,1]))
    assert score.describe(rows)['trained']['lost_openers']==1
