import numpy as np

from scripts.experimental import tt649_forecast_gap as F, tt647_centering as C
from scripts.experimental.tt4_transfer_trial import _read, _hash

D = F.D


def test_student_readout_omits_the_whole_practice_release():
    basis = D.Basis()
    omit = basis.groups[0]
    k = basis.x[0]
    basis.read(k,"self",omit)
    reduced = basis.models["self",omit]
    assert len(reduced.x)<len(basis.x)
    np.testing.assert_array_equal(reduced.x,basis.x[basis.groups!=omit])
    np.testing.assert_array_equal(reduced.y,basis.y[basis.groups!=omit].reshape(len(reduced.x),-1))


def test_unshifted_prediction_and_two_phase_motor_preserve_the_direct_reference():
    basis = D.Basis()
    k = basis.x[0]
    y,slopes = C.directions(basis.expert,k)
    np.testing.assert_allclose(y,basis.read(k,"prior"),rtol=0,atol=1.e-12)
    assert slopes.shape==(3,10,5)
    stride,lo,hi = limits = D.prior.limits()
    ref = (lo+hi)*.5
    path = D.achievable(y,ref,ref,limits)
    variants = C.before.motor(path,ref,C.before.experiments(),limits)
    assert variants.shape==(21,21,6)
    np.testing.assert_allclose(path,variants[0],rtol=0,atol=1.e-12)
    assert np.all(variants<=hi) and np.all(variants>=lo)
    delta = np.diff(variants,axis=1,prepend=np.broadcast_to(ref,(len(variants),1,len(ref))))
    assert np.all(np.abs(delta)<=.8*stride+1.e-12)
    assert not delta[:,10:].any() and not delta[:,:,5].any()


def test_native_reissue_includes_all_changes_and_preserves_clearance():
    report = F.T.ROOT/"summary.json"
    rows = _read(report)["rows"]
    proofs = _read(F.T.ROOT/"signed.json")
    assert proofs["summary"]==_hash(report)
    changed = {r["id"]:r for r in rows if r["stock"]["legal"]!=r["prior"]["legal"]}
    assert {v["id"] for v in proofs["proofs"]}==set(changed)
    assert len(changed)==len(proofs["proofs"])==6
    for v in proofs["proofs"]:
        r = changed[v["id"]]
        assert v["grade"]==r["prior"]
        assert v["source"]==r["sha256"]==_hash(F.T.ROOT/f'{v["id"]}-prior.json.gz')
        assert v["clearance"]["samples"] and not v["clearance"]["penetration_samples"]


def test_reconstructed_grades_reproduce_original_forecast_errors():
    s = _read(F.ROOT/"summary.json")
    assert s["protocol"]==_hash(F.PLAN)
    assert len(s["files"])==24
    assert all(_hash(F.ROOT/k)==v for k,v in s["files"].items())
    assert s["metrics"]["short"]["wrong"]["forecast"]==_read(F.T.ROOT/"summary.json")["wrong"]
    assert set(s["metrics"]["full"]["ordered"])==set(s["changed"])
