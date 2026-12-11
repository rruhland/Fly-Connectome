import numpy as np

from scripts.experimental import tt629_joint_projection as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_reference_projection_never_exceeds_joint_limits_or_stride():
    ref = np.zeros(6)
    stride = np.ones(6)*.1
    hi = np.ones(6)*.22
    for sign in (-1,1):
        a = T.T.attainable(sign*np.ones((21,6)),ref,stride,-hi,hi)
        np.testing.assert_allclose(np.array(a)[:4,0],sign*np.array([.08,.16,.22,.22]))


def test_joint_assignments_decrease_fit_objective_and_leave_infeasible_out():
    p = _read(T.PLAN)
    trace = p["projection"]
    assert np.all(np.diff([r["loss"] for r in trace])<=1e-9)
    assert len(p["training"])==56 and all(r["n"]>0 for r in p["training"])
    assert set(c["id"] for c in p["cases"]).isdisjoint(
        c["id"] for g in _read(T.T.PLAN)["groups"] for c in g)


def test_all_changed_shots_replayed_both_roles():
    summary = _read(T.ROOT/"summary.json")
    signed = _read(T.ROOT/"signed.json")
    assert signed["summary"]==_hash(T.ROOT/"summary.json")
    for role in T.ROLES:
        proofs = [v for v in signed["proofs"] if v["role"]==role]
        assert [v["i"] for v in proofs]==summary["stats"][role]["saved"]+summary["stats"][role]["lost"]
        assert all(v["source"]==summary["rows"][v["i"]]["sha256"] and
                   not v["clearance"]["penetration_samples"] for v in proofs)
