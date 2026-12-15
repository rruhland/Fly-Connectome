import numpy as np
from scripts.continual import archive_score as score


def test_fixed_height_rule_and_diagnostic_union():
    old = np.array([True,True,False,False])
    recorded = ~old
    low = np.array([True,False,True,False])
    stats = score.compare(old,recorded,low,np.arange(4))
    assert stats['mixed']==dict(n=2,added=[3],lost=[1])
    assert stats['either']['n']==4


def test_recomputed_tape_outcomes():
    d = score.report()
    assert d==score.read(score.ROOT/'results.json')
    assert d['results']['rapid_upper']['clamp']['legal']['recorded']['n']==21
