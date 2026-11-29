import numpy as np

from scripts.experimental import tt188_stale_warm as study


def test_count_retained_actions_as_multisets_and_separately_by_slot():
    a=[dict(mode='short',paths=['a','a','c','d'])]
    b=[dict(mode='short',paths=['q','a','c','a'])]
    assert study.compare_batches(a,b)==[dict(batch=0,purpose='short',ordinary=4,drop=4,
                identical_candidates=3,kept_same_slot=2)]


def test_goals_are_compared_without_a_geometry_tolerance():
    a=np.zeros((21,6))
    b=a.copy()
    b[20,4]=1.e-16
    assert study.nphash(a)!=study.nphash(b)
    assert study.nphash(a)==study.nphash(a.copy().astype('f'))
