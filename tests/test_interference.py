import numpy as np
from scripts.continual import interference as i


def test_probes_on_distinct_later_launches_only():
    a,b,c,d = [i.s.load(set(),k)[0] for k in range(4)]
    prior,test = i.s.combine(a,b),i.s.combine(c,d)
    steps,probes = i.history(prior,test)
    r = i._read(i.ROOT/'results.json')
    assert all(i.digest(f)==h for f,h in r['pins'].items())
    assert steps==r['steps'] and probes==r['probes']
    assert len(probes)==149 and i.grade(probes)==r['summary']['all']['all']
    for row in probes:
        j,k = row['i'],row['k']
        assert j<k and test['launch'][j]!=test['launch'][k]
        if j+1==k:
            assert row['after']==steps[k]['choice']
    # Future probes can be scored without writing their counterfactual awards.
    result = test['survived'].copy()
    for j,step in enumerate(steps):
        mask = np.arange(result.shape[1])!=step['choice']
        result[j,mask] = ~result[j,mask]
    steps2,probes2 = i.history(prior,dict(test,survived=result))
    assert steps==steps2
    assert [r['after'] for r in probes]==[r['after'] for r in probes2]
