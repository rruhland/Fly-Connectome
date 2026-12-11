import numpy as np
import pytest

from scripts.experimental import tt619_late_memory as T, tt620_late_transfer as R
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_recall_rejects_duplicate_hits_and_returns_only_five_references():
    key = np.zeros((5,16))
    key[:,0] = [0,.03,.12,.4,.25]
    bank = T.Library(dict(key=key,ref=np.arange(5*5*5).reshape(5,5,5),leg=[0,0,1,2,3],n=4))
    ids,refs = bank.read(*[np.zeros(6) for _ in range(3)])
    assert ids==[0,2,4]
    assert refs.shape==(3,5,5)


@pytest.mark.parametrize("course",[T,R])
def test_every_changed_mean_outcome_reproduced_with_clearance(course):
    s = _read(course.ROOT/"summary.json")
    native = _read(course.ROOT/"signed.json")
    assert s["protocol"]==native["protocol"]==_hash(course.PLAN)
    if course is T:
        flips = [x["i"] for x in s["rows"] if x["labels"]["original"]!=x["labels"]["mean"]]
    else:
        flips = sorted(s["all"]["saved"]+s["all"]["lost"])
    assert flips==[v["i"] for v in native["proofs"]]
    for v in native["proofs"]:
        assert v["source"]==s["rows"][v["i"]]["source"]
        assert not v["clearance"]["penetration_samples"]
