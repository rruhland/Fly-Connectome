import numpy as np

from scripts.experimental import tt635_earned_preparation as T
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_recursive_memory_agrees_with_direct_regularized_solution():
    rng = np.random.default_rng(635)
    x = rng.normal(size=(12,21))
    x[2] = x[1]
    y = rng.normal(size=(12,50))
    m = T.Memory()
    for k,d in zip(x,y):
        m.teach(k,d)
    expected = np.linalg.solve(T.J.kernel(x,x)+T.J.RIDGE*np.eye(len(x)),y)
    np.testing.assert_allclose(m.weights,expected,atol=1.e-12)


def test_training_ties_protect_existing_movement():
    r = dict(advantage=0,stock=[0,1,0],guide=[1,0,0])
    assert not T.preference(r,"paired")
    assert T.preference(r,"base") and T.preference(r,"imitate")
    assert not T.preference(dict(r,stock=[1,0,0]),"base")


def test_all_new_physical_results_have_independent_signed_receipts():
    summary = _read(T.ROOT/"summary.json")
    proofs = _read(T.ROOT/"signed.json")
    assert proofs["summary"]==_hash(T.ROOT/"summary.json")
    assert len({r["id"] for r in summary["rows"]})==16
    for role in T.ROLES:
        stats = summary["stats"][role]
        rows = [r for r in proofs["proofs"] if r["role"]==role]
        assert [r["id"] for r in rows]==stats["saved"]+stats["lost"]
        assert all(r["clearance"]["penetration_samples"]==0 for r in rows)
