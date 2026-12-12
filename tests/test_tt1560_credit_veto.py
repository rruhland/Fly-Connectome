import numpy as np
from scripts.experimental import tt1560_credit_veto as V


def test_stored_replies():
    results = V._read(V.ROOT/'summary.json')
    assert results == V.report()
    for panel, n in [('source', 33), ('tt1508', 14), ('tt1504', 1)]:
        row = results[panel]
        assert row['stats']['k4']['legal'] == n
        assert row['stats']['k4']['lost'] == 0
        assert sum(map(len, row['missed'].values())) == row['n'] - row['prior']
    test = results['tt1508']
    assert test['missed']['recovered'] == [7] and test['picks'][7] == 12
    assert test['stats']['no_veto']['lost'] == 5
    assert test['stats']['cross_only']['saved'] == 0


def test_held_rows_and_derived_actions_have_no_vote():
    groups = np.repeat(np.arange(10), 2)
    x = np.arange(20)[:, None] * np.ones((1, 16))
    query = x[:1].copy()
    held = (groups == 0)[None]
    origin = np.array([1, 19])
    y = np.zeros((20, 3), dtype=bool)
    y[:, 2] = True
    result = V.decide(x, y, groups, origin, query, held)
    assert result[0]['k4'] == [2]
    assert result[1][0]['near'] == [2, 4, 6, 8]
    y[:2] = True
    y[:, 1] = True
    x[:2] = 1.e6
    assert V.decide(x, y, groups, origin, query, held) == result
    y[4, 0] = True
    assert V.decide(x, y, groups, origin, query, held)[0]['k4'] == [0]
