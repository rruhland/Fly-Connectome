import numpy as np
from scripts.continual import rate_population as policy,rate_population_score as score


def test_action_basis():
    w = policy.maps()
    assert len(w)==23
    np.testing.assert_array_equal(w[0],np.eye(5))
    for a,b in zip(w[1:-2:2],w[2:-2:2],strict=True):
        np.testing.assert_allclose(a@b,np.eye(5),atol=1e-12)
    u = np.random.default_rng(42).uniform(-.8,.8,(46,5))
    p = policy.proposals(u)
    np.testing.assert_array_equal(p[0],u)
    assert abs(p).max()<=.8


def test_signed_or_relative():
    f = np.zeros(6)
    y = np.zeros(23)
    y[0] = y[4] = 1
    m = [(f,y,1)]
    assert policy.choose(m,f,'signed')==4
    assert policy.choose(m,f,'benefit')==0
    assert policy.choose(m,f,'reverse')==3
    assert policy.choose(m,f,'sparse')==4
    y[0] = 0
    assert policy.choose(m,f,'benefit')==4
    assert policy.choose([(f,y,0)],f,'sparse')==0


def test_policy_sees_only_preceding_ids():
    d = score._read(score.ROOT/'results.json.gz')
    assert all(score.digest(k)==v for k,v in d['pins'].items())
    for g in d['groups']:
        rows = g['rows']
        assert score.headroom(rows)==g['bounds']
        if not d['gate']:
            continue
        assert score.summarize(rows)==g['all']
        for i,r in enumerate(rows):
            predecessors = [v for v in rows[:i] if v['id']!=r['id']]
            assert len(predecessors)==r['n']
            m = []
            for v in predecessors:
                s = v['selected']
                y = np.full(23,np.nan)
                y[2*s+1:2*s+3] = v['legal'][2*s+1:2*s+3]
                m.append((v['f'],y,s))
            assert policy.choose(m,np.asarray(r['f']),'sparse')==r['actions']['sparse']
