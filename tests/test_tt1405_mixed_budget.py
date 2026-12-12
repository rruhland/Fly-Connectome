import json
import math
from scripts.experimental import tt1405_mixed_budget as study


def test_public_onset():
    assert study.family([0., -.53, 1., -1.5, -5., 1.]) == 'left'
    assert study.family([0., -.53, 1., 1.5, -5., 1.]) == 'right'
    assert study.family([.35, -.53, 1., 0., -4.25, 1.]) == 'other'


def test_recompute_mixed_budget():
    data = study.build()
    assert data == json.loads((study.ROOT / 'summary.json').read_text())
    assert data['pooled']['earned'] == [66, 114]
    unique = data['distinct']
    assert unique['earned'] == [46, 82]
    assert unique['first'] == [18, 26]
    assert unique['opening_wings'] == [3, 3]
    b = unique['budget']['both']
    assert b['later_fault'] == 13 / 56
    assert math.isclose((1 - b['first_fault']) * (1 - b['later_budget'])**28, .5)
    assert sum(r['shared'] for r in data['comparison']['witness']) == 3
    assert data['comparison']['thresholds']['4.75']['earned'] == [3, 17]
