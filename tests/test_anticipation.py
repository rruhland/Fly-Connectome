import numpy as np
from scripts.continual import anticipation as a, anticipation_score as score


def test_prefix_causal_and_only_two_joints():
    rng = np.random.default_rng(44)
    u = rng.uniform(-.8,.8,(8,5))
    ref = np.zeros(5)
    goal = rng.normal(size=(7,2))
    limits = np.array([[.08]*5,[-1.]*5,[1.]*5])
    out = a.prefix(u,ref,goal,limits)
    np.testing.assert_array_equal(out[0],u)
    for n in range(1,8):
        np.testing.assert_array_equal(a.prefix(u[:n],ref,goal,limits),out[:,:n])
    assert not np.ptp(out[:,:,[0,3,4]],axis=0).any()
    assert abs(out).max()<=.8


def test_learner_only_uses_own_movement():
    with np.load(a.DATA) as src:
        d = dict(src)
    path = np.r_[score.BLOCKS['practice'],score.BLOCKS['test']]
    for j in range(len(a.ROLES)):
        m = a.Memory()
        for i in path:
            x,raw = d['x'][i],d['raw'][i]
            np.testing.assert_allclose(m.predict(x,raw)[j],d['goal'][i,j],atol=1.e-12)
            mask = np.arange(len(a.ROLES))!=j
            labels = d['actual'][i].copy()
            labels[mask] = -42.
            m.update(x,raw,labels,d['win'][i]^mask,d['index'][i])


def test_paired_scoring_and_changed_prefixes():
    out = score.report()
    assert out==a.read(a.ROOT/'results.json')
    assert not out['advance']
    assert out['panels']['high']['additional']==[52]
    with np.load(a.DATA) as data:
        test = score.BLOCKS['test']
        assert (abs(data['tapes'][test,2,:8]-data['tapes'][test,1,:8]).max((1,2))>1.e-6).sum()==29
        assert not np.ptp(data['win'][test,1:].astype(int),axis=1).any()
        assert not np.ptp(data['stress'][test,1:].all(2).astype(int),axis=1).any()
