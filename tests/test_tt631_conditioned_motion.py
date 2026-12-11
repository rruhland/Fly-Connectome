from scipy.spatial import cKDTree
import numpy as np

from scripts.experimental import tt631_conditioned_motion as T, tt632_reobserve as compare
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_no_innovation_leaves_initial_affine_solution_unchanged():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(100,21))
    y = rng.normal(size=(100,25))
    z = np.ones_like(x)
    prior,ball,body = T.posterior(x,y,z,x[0],z[0],cKDTree(x))
    np.testing.assert_allclose(prior,T.J.Prior(x,y).predict(x[0]),atol=1e-12)
    np.testing.assert_allclose(ball,prior,atol=1e-12)
    np.testing.assert_allclose(body,prior,atol=1e-12)


def test_held_count_matches_physical_refresh_bank():
    s = _read(T.ROOT/"summary.json")
    with np.load(compare.MODEL) as bank:
        assert len(set(bank["source"]))==len(s["results"])==12
        assert len(bank["x"])==sum(r["n"] for r in s["results"])==1210


def test_reissued_changed_outcomes_have_geometry_checks():
    s = _read(compare.ROOT/"summary.json")
    replay = _read(compare.ROOT/"signed.json")
    assert replay["summary"]==_hash(compare.ROOT/"summary.json")
    for role in compare.ROLES:
        proofs = [r for r in replay["proofs"] if r["role"]==role]
        assert [r["id"] for r in proofs]==s["stats"][role]["saved"]+s["stats"][role]["lost"]
        assert all(not r["clearance"]["penetration_samples"] for r in proofs)
