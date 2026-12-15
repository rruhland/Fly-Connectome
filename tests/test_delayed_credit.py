import numpy as np
from scripts.continual import delayed_credit as learner, credit_score as score
from scripts.continual.credit_games import ROOT,_read


def test_regularized_rewards_equal_batch_solution():
    rng = np.random.default_rng(230)
    x = rng.normal(size=(17,11))
    x[:,1] = np.arange(len(x))%2
    y = rng.integers(2,size=(17,2))
    r = learner.Estimate()
    for u,v in zip(x,y):
        r.observe(u,v)
    np.testing.assert_allclose(r.predict(x),x@np.linalg.solve(x.T@x+np.eye(11),x.T@y),atol=1.e-12)


def test_feedback_cannot_change_its_own_choice_or_next_choice():
    rng = np.random.default_rng(51)
    n = 12
    x = rng.normal(size=(n,2,8))
    x[:,:,1] = [0.,1.]
    y = rng.integers(2,size=(n,2,2))
    groups = np.arange(n)//3
    train,test = np.arange(4),np.arange(4,n)
    for name in ('online','cold','reset','unrelated','immediate','wins','faults'):
        baseline = score.play(x,y,groups,train,test,name)[0]
        for j,i in enumerate(test):
            other = y.copy()
            other[i:] = 1-y[i:]
            np.testing.assert_array_equal(score.play(x,other,groups,train,test,name)[0][:j+2],baseline[:j+2])
        altered = y.copy()
        altered[test,1-np.array(baseline)] = 1-altered[test,1-np.array(baseline)]
        np.testing.assert_array_equal(score.play(x,altered,groups,train,test,name)[0],baseline)


def test_no_opponent_miss_can_mark_a_second_win():
    d = _read(ROOT/'results.json')
    v = np.array(d['feedback'])
    assert v.shape==(62,2,2)
    assert np.all(v[:,:,0]>=v[:,:,1])
    assert len(d['effects'])==v[:,1,0].sum()
    assert sum(not r['reply'] for r in d['effects'])==1
    for row in d['effects']:
        assert row['next']==v[row['index'],1,1]
        assert not row['next'] or row['reply']
    for p in d['panels']:
        assert all(z['total']<=p['oracle'] for z in p['players'].values())


def test_immediate_only_does_not_use_successor():
    r = learner.Estimate()
    x = np.array([[1.,0.],[1.,1.]])
    r.observe(x[0],[0,0])
    r.observe(x[1],[0,1])
    assert learner.Player('immediate',r).choose(x)==0
    assert learner.Player('online',r).choose(x)==1
