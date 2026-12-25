import numpy as np

from scripts.continual import history_effect as run,history_effect_score as score


def test_change_only_reader_at_identical_cues():
    d = run.worker._read(run.ROOT/'results.json')
    assert sum(map(len,d['groups']))==153
    for i,group in enumerate(d['groups']):
        assert score.grade(group,i)==d['metrics'][i]
        baseline = run.ROLES[i]
        m = d['metrics'][i]['all']
        for k in (run.ROLES[i^1],run.ROLES[i^2]):
            assert not m[k]['gains'] and not m[k]['losses']
            assert m[k]['legal']==m[baseline]['legal']
        assert m[run.ROLES[i|1]]['gap']<m[run.ROLES[i&2]]['gap']
    assert d['pairs']==[score.compare(*d['groups'][i:i+2]) for i in (0,2)]


def test_observer_updates_with_actual_sent_commands():
    limits = np.tile(np.array([[.08],[-1.],[1.]]),(1,5))
    priors = run.live.lessons(set())
    a,b = [run.Reader(limits,priors) for _ in range(2)]
    for m in (a,b):
        m.begin()
        m.start(np.zeros(5))
    rng = np.random.default_rng(64)
    for _ in range(20):
        q = rng.normal(0,.05,5)
        u,gain,center = a.act(q,np.zeros(5),rng.normal(0,.2,5))
        x,y = run.update(b,q,u)
        for left,right in ((x,gain),(y,center),(a.refs,b.refs),(a.likelihood,b.likelihood)):
            np.testing.assert_array_equal(left,right)
