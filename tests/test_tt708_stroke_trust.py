import numpy as np
from scripts.experimental import tt708_stroke_trust as M, tt708_report as R


def test_only_executed_expert_gets_credit_and_start_state_is_stable():
    sample = np.zeros(5)
    practice = np.array([sample]),np.ones((1,2))
    mem = M.Memory("carry")
    first = mem.select(sample,practice)
    assert first["action"]==1
    initial = mem.state()
    mem.update(first,False)
    assert initial==dict(keys=[],labels=[])
    second = mem.select(sample,practice)
    assert second["action"]==0
    assert second["estimate"][0]==first["estimate"][0]
    assert second["estimate"][1]<first["estimate"][1]
    mem.update(second,True)
    third = mem.select(sample,practice)
    assert third["estimate"][0]>second["estimate"][0]
    assert third["estimate"][1]==second["estimate"][1]
    assert M.Memory("carry",mem.state()).select(sample,practice)==third


def test_frozen_without_visits_and_distant_invariance():
    key = np.zeros(5)
    practice = np.array([key]),np.array([[1,-1]])
    for role in ("drive","frozen"):
        mem = M.Memory(role)
        e = mem.select(key,practice)
        assert e["action"]==int(role=="drive")
        mem.update(e,False)
        assert mem.n==0
    mem = M.Memory("carry")
    a = mem.select(key,practice)
    mem.update(mem.select(key+100.,practice),False)
    assert mem.select(key,practice)==a


def test_geometry_has_no_hidden_states():
    x = [0.,-1.13,.9,1.,-4.,.5]
    z = M.features(x,.15)*M.SCALE
    np.testing.assert_allclose(z,[.12,.1,.90095,1.,6.])


def test_promotion_needs_strict_comparisons():
    stock = dict(zeros=4,total=154,median=5)
    results = {k:stock for k in ("stock","reset","frozen")}
    results["drive"] = dict(zeros=3,total=160,median=6)
    results["carry"] = dict(zeros=2,total=182,median=6)
    assert R.gate(results)==dict(carry=False,drive=True)
    results["carry"]["median"] = 7
    assert R.gate(results)["carry"]
