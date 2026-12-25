import numpy as np

from scripts.continual import follow_turns_score as study


def test_subthreshold_velocity_does_not_erase_history():
    x = np.zeros((7,5))
    x[:,0] = [0.,1.,1.,0.,1.,2.,3.]
    result = study.run.measure(x)
    assert result['times'][0]==[2,3] and result['adjacent']==1


def test_grade():
    d = study.load(study.ROOT/'results.json',set())
    rows = [r for i in range(4) for r in study.load(study.ROOT/f'case-{i}.json.gz',set())['rows']]
    assert all(d[k]==v for k,v in study.grade(rows).items())
    assert all(6<r['n']<=r['m']<=46 for r in rows)
