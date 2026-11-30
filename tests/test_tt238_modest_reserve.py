"""Public reserve registration and sealed receipt checks."""
import numpy as np
from scripts.experimental import tt238_modest_reserve as t
from scripts.experimental import tt238_reserve_replay as v


def test_contact_fit_uses_actual_blade_pose_and_velocity():
    q=np.arange(12,dtype=float)
    z,d=t.terminal_target(q,q)
    np.testing.assert_array_equal(z,np.zeros(12))
    assert d["blade_velocity"]==q[6:].tolist()
    actual=q.copy()
    actual[5]+=.25
    r,_=t.terminal_target(q,actual)
    assert r[5]==1.5 and np.count_nonzero(r)==1


def test_replayed_tapes_pay_and_match_prospective_cases():
    p=t._read(t.PLAN)
    out=t._read(t.OUT)
    replay=t._read(v.OUTPUT)
    assert p["excluded"] and not {r["card"]["id"] for r in p["cases"]} & set(p["excluded"])
    assert out["complete"] and out["protocol"]==replay["protocol"]==t._hash(t.PLAN)
    assert replay["physical"]==t._hash(t.OUT)
    rows=out["rows"]
    assert [r["case"]["card"]["id"] for r in rows]==list(t.IDS)
    assert [r["simple"]["stock"]["answered"] for r in rows]==[False,False,True,True]
    assert all(r["simple"]["modest_blind"]["answered"] for r in rows)
    assert [r["net"] for r in replay["rows"]]==[False,True,False,False]
    assert all(r["clearance"]["penetration_samples"]==0 for r in replay["rows"])
    assert all(r["handoff"]["modest"]["error_to_reserve"]<.021 for r in rows)
    for r in rows[:2]:
        s=r["teacher"]["stock"]["candidates"]
        b=r["teacher"]["modest"]["candidates"]
        assert len(s)==len(b)==7
        assert not any(c["actual"]["boundary_valid"] for c in s+b)
