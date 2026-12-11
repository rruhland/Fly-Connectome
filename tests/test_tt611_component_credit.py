import numpy as np
import pytest

from scripts.experimental.tt611_component_credit import Credit, MASKS, Stroke


class Memory:
    def query(self,key):
        return np.full((2,5),.8)


def test_binary_complements_and_scope():
    x = np.array([0.,-1.,1.,0.,-3.,0.])
    q = np.zeros(6)
    args = (None,x,q,q,np.ones(6),-np.ones(6),np.ones(6),q,q)
    for m in MASKS:
        other = "".join(str(1-int(v)) for v in m)
        assert other in MASKS
        a,b = Stroke(Memory(),m),Stroke(Memory(),other)
        for i in range(20):
            u = a(*args)
            np.testing.assert_array_equal(u+b(*args),[.4]*5+[0.])
            start = 2*(i>=10)
            assert u[0]==.4*int(m[start]) and u[4]==.4*int(m[start+1])
        np.testing.assert_array_equal(a(*args),q)


def test_good_and_bad_outcomes_both_change_future_behavior():
    policy = Credit()
    assert policy.choice()=="0000"
    y = [int(m[0]) for m in MASKS]
    policy.update(y)
    assert policy.choice()[0]=="1" and policy.preference()[1].tolist()==[4,0,0,0]
    policy.update([1-k for k in y])
    assert policy.choice()=="0000"
    with pytest.raises(ValueError):
        policy.update([None]*8)


def test_unmatched_comparison_cannot_change_decision():
    from scripts.experimental import tt611_component_credit as study
    from scripts.experimental.tt611_exact_subset import SKIP
    plan = study._read(study.PLAN)
    fit = study._read(study.FIT)
    assert len(fit["rows"])==32 and fit["rows"][SKIP]["id"]==6448
    for possible in (0,1):
        learned,permuted = Credit(),Credit()
        total = control = 0
        for i,r in enumerate(fit["rows"]):
            y = [possible if v is None else v for v in r["rewards"]]
            total += y[MASKS.index(learned.choice())]
            control += y[MASKS.index(permuted.choice())]
            learned.update(y)
            permuted.update([y[j] for j in plan["shuffles"][i]])
        assert learned.choice()==fit["policy"]["mask"]=="0101"
        assert max(learned.preference()[0])==1
        assert total==fit["pre_update"] and control==fit["shuffled_pre_update"]
