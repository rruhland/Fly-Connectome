import numpy as np
from scripts.continual import load_response as job, load_score as score


def test_limited_interventions():
    q = np.array([1.,-.4,.7,-.39,1.])
    moves = job.variants(q,17.5)
    np.testing.assert_array_equal(moves[0][0],q)
    diff = np.stack([p-q for p,t in moves])
    np.testing.assert_allclose(diff[:,3],[0,.03,-.03,0,0])
    np.testing.assert_array_equal(diff[:,[0,1,2,4]],0.)
    np.testing.assert_array_equal([t-17.5 for _,t in moves],[0,0,0,-.25,.25])


def test_pooled_preferences_break_ties_in_fixed_order():
    x = np.zeros((2,142,5),bool)
    x[0,:5,[1,3]] = True
    x[1,:5,[2,4]] = True
    choice,common = score.preferences(x)
    np.testing.assert_array_equal(choice,[1,2])
    assert common==1
    x[:,:5,0]=True
    choice,common = score.preferences(x)
    np.testing.assert_array_equal(choice,[0,0])
    assert common==0


def test_held_and_shifted_outcomes_do_not_affect_practice():
    cases = [score.load(i)[0] for i in range(2)]
    def choices():
        return [v['picks'] for v in score.assess(*cases,0)['policies'].values()]
    before = choices()
    for d in cases:
        d['win'][score.RAPID] ^= True
        d['stress'][:] = False
    assert choices()==before


def test_all_receipts():
    assert score.report()==job.read(job.ROOT/'results.json')
