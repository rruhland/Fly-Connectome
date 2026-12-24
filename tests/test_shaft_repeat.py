from itertools import product
import json
import numpy as np
from scripts.continual import shaft_repeat as study,shaft_repeat_score as score


def test_independent_cells_and_starts():
    keys=[study.conditions(i) for i in range(24)]
    assert len({t['seed'] for t in keys})==24
    assert {(t['flex'],t['mode'],t['swap'],t['sign']) for t in keys}==set(product(
        [False,True],['roll','slow'],[False,True],[-1,0,1]))


def test_outlier_and_longest_counts_match_case_histories():
    data=json.loads((study.ROOT/'results.json').read_text())
    groups=data['groups']
    for k,g in groups.items():
        assert len(g)==24
        scores=data['scores'][k]
        assert np.median([t['longest'] for t in g])==scores['median_run']
        assert sum(t['longest']>=8 for t in g)==scores['at_least'][7]
        assert sum(sum(t['active']) for t in g)==scores['all_active']
        if k!='center':
            delta=np.array([sum(x['active'])-sum(y['active']) for x,y in zip(groups['center'],g)])
            assert data['effects'][k]['total_trim']==delta.sum()-delta.max()
            assert score.compare(groups['center'],g)==data['effects'][k]
