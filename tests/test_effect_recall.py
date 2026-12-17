import numpy as np
from scripts.continual import effect_recall as agent,effect_recall_score as check


def test_matching_effects():
    lesson = np.full((5,21),-40.)
    lesson[:,4] = 0.
    other = np.roll(lesson,2,axis=1)
    empty = agent.retrieve([],lesson,'address')[0]
    np.testing.assert_allclose(empty,agent.axis.Store().read(lesson))
    m,w = agent.retrieve([other,lesson],lesson,'address')
    assert w[2]>.99 and w[0]>w[1]
    assert np.isclose(sum(w),1.) and np.isfinite(m).all()
    assert agent.retrieve([other,lesson],lesson,'nearest')[1]==[0.,0.,1.]


def test_recall_summary():
    d = check._read(check.ROOT/'results.json')
    assert all(check.digest(k)==v for k,v in d['pins'].items())
    assert check.assess(d['panels'])==d['decision']
    for i,panel in enumerate(d['panels']):
        rows = check._read(check.ROOT/f'case-{i}.json.gz')['rows']
        assert {k:check.summary(v) for k,v in check.phases(rows).items()}==panel
        for r in rows:
            u = np.asarray(r['issued'])
            np.testing.assert_array_equal(u[:,:6],np.repeat(u[:1,:6],len(u),axis=0))
