import numpy as np
from scripts.experimental import tt624_demonstration_value as T, tt624_report as R
from scripts.experimental.tt4_transfer_trial import _read


def test_candidates_and_grouped_releases():
    assert len(set(T.GROUPS))==29
    s = _read(T.ROOT/"summary.json")
    groups = {}
    for r in s["rows"]:
        assert groups.setdefault(r["parent"],r["fold"])==r["fold"]
    assert len(groups)==36
    assert s["trials"]==55*29


def test_pairs_ranked_within_the_same_arrival():
    labels = np.array([0,1,0],dtype=bool)
    assert R.order(labels,np.array([1,1,0]))==.75
    assert R.order(~labels,np.array([1,1,0]))==.25
    assert R.order(np.ones(3,dtype=bool),np.ones(3)) is None
