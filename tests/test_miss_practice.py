import numpy as np
from scripts.continual import miss_practice_score as score


def test_practice_coverage():
    report = score.report()
    assert report==score._read(score.ROOT/'results.json')
    assert len(report['overall']['rows'])==15
    assert sum(p['forecast']['stable'] for p in report['panels'])==report['overall']['totals']['forecast']['stable']


def test_no_option_counts_as_failure():
    data = dict(target=np.full((1,3,3,4,23),np.nan),approach=np.full((1,3,3,4,19),np.nan),
                award=np.zeros((1,3,3,4,3),bool),index=np.array([0]),launch=np.array([1]),leg=np.array([1]),
                unique=np.ones(1),branches=np.ones(1))
    for v in score.measure(data)['totals'].values():
        assert all(x==0 for x in v.values())
