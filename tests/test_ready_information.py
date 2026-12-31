"""CL1941. Probe effort, information timing, motor causality and independent checks."""
import json

import numpy as np
import pytest

from scripts.continual import ready_information as model
from scripts.continual import ready_information_fit as fit
from scripts.continual import ready_information_trial as study
from scripts.continual import ready_information_audit as audit
from scripts.continual import directional_response as earlier


def test_signed_archive_has_identical_predictions_and_finite_memory():
    assert study.verify_desk(fit.library()) == dict(receipts=395, longest_quiet=11)
    v = fit.pulse(fit.FIXED)
    positive = model.responses(v, fit.library())
    negative = model.responses(-v, fit.library())
    assert np.any(positive[..., 0] != positive[..., 2])
    np.testing.assert_array_equal(negative[..., 0], negative[..., 2])
    np.testing.assert_allclose(positive[-3:], 0., atol=1.e-10)


def test_shared_terminal_gain_required():
    p = np.zeros((3, 3, 3, 9))
    p[1, 2, 0, 8] = 1.
    with pytest.raises(ValueError):
        model.sampled(p)
    with pytest.raises(ValueError):
        model.responses([[np.nan]*3], fit.library())


def test_closed_pulses_have_same_duration_travel_peak_and_energy():
    proposals = list(fit.candidates())
    assert len(proposals) == len(set(proposals)) == 288
    for v in proposals:
        u = fit.pulse(v)
        assert u.shape == (24, 3)
        assert abs(u.cumsum(0)).max() == 6 and abs(u).max() == 2
        assert abs(np.diff(u, axis=0, prepend=0.)).max() <= 2
        assert (u**2).sum() == 60 and abs(u).sum() == 36
        assert not u.sum(0).any() and not u[-12:].any()


def test_update_does_not_depend_on_future_receipts():
    proposal = fit.pulse(fit.FIXED)
    predicted = model.responses(proposal, fit.library())
    lag = np.rint(predicted[..., 2])
    a = model.calibrate(predicted[:5], lag[:5])
    lag[5:] += 8.
    np.testing.assert_array_equal(a, model.calibrate(predicted[:5], lag[:5]))
    np.testing.assert_allclose(model.probability(a).sum(-1), 1.)
    assert np.all(model.probability(a)[:, 2] > model.probability(a)[:, 0])


def test_controller_handles_fresh_cold_motion_and_stops():
    r = model.Rate(np.ones((1, 9)))
    mass = np.ones((1, 3, 3))/3.
    u = np.array([[4., -4., 0.]])
    step = r.act(u, mass)
    assert np.all(abs(step) <= 4) and np.all(step*u >= 0)
    r.act(2*u, mass)
    brake = r.act(u, mass, holding=True)
    assert np.all(abs(brake) <= 4)
    np.testing.assert_array_equal(r.act(np.zeros_like(u), mass, holding=True), 0.)
    r.reset()
    np.testing.assert_array_equal(r.act(u, mass), step)


@pytest.fixture(scope="module")
def data():
    return study.source.read(study.TRIAL)


def test_responses_recomputed_independently_for_all_executed_tapes(data):
    # Construct the direct truncated linear interpolation matrix from CL1939.
    # The causal player uses a different finite moving sum with explicit plateau.
    curves = fit.source.read(fit.ARCHIVE)["curves"]
    for field, n in (("ready", 24), ("task", 31)):
        impulse = np.zeros((n, n))
        basis = np.stack([earlier.basis(np.broadcast_to(d[:, None], (n, 3)))[:, 0]
                          for d in np.eye(n)])
        assert basis.shape == (*impulse.shape, 9)
        maps = np.einsum("tpk,hjak->hjatp", basis, np.array([curves[k] for k in fit.MODES]))
        for name, row in data["panels"].items():
            if field == "ready":
                u = np.broadcast_to(data["probes"], (96, 10, n, 3))
                sample, timing = row["ready"], row["initial"]
            else:
                u = np.array(row["u"])
                sample, timing = row, row["actual"]
            positive = np.maximum(u, 0.)
            early = positive*(np.cumsum(u < 0., axis=2) == 0)
            commands = np.stack((u-positive, positive-early, early), axis=2)
            response = np.einsum("nrjta,hjatp->nrpah", commands, maps, optimize=True)
            mass = study.truth(np.array(timing))
            y = np.einsum("nrpah,nah->nrpa", response, mass)*np.array(row["gain"])[:, None, None]
            np.testing.assert_allclose(y, sample["y"], atol=1.e-9)
            ix = slice(0, 24) if field == "ready" else slice(24, 55)
            noise = np.array(data["env"]["noise"])[:, None, ix]
            phase = np.array(data["env"]["phase"])[:, None]
            np.testing.assert_array_equal(np.floor(y+noise+phase+.5), sample["q"])


def test_no_informative_preparation_equals_erased_and_opposite_conditions(data):
    index = study.ROLES.index
    for row in data["panels"].values():
        v = np.array(row["u"])
        np.testing.assert_array_equal(v[:, index("idle")], v[:, index("negative")])
        np.testing.assert_array_equal(v[:, index("erase")], v[:, index("negative")])
        p = np.array(row["mass"])
        np.testing.assert_allclose(p[:, index("erase"), 0], 1./3.)
        np.testing.assert_array_equal(p[:, index("frozen"), 0], p[:, index("frozen"), 20])
        # Reversed summation order changes the softmax denominator at machine precision.
        np.testing.assert_allclose(p[:, index("learned"), 0], p[:, index("wrong"), 0, :, ::-1],
                                   atol=1.e-15, rtol=0.)


def test_family_changes_cannot_leak_into_first_command(data):
    for key in ("delay", "lead"):
        current = data["panels"][key]
        changed = data["panels"][key+"_changed"]
        assert current["ready"] == changed["ready"]
        # The informed comparator intentionally knows the replacement.
        np.testing.assert_array_equal(np.array(current["u"])[:, :-1, 0],
                                      np.array(changed["u"])[:, :-1, 0])


def test_active_limits_and_bounds(data):
    bounds = json.loads(audit.OUTPUT.read_text())
    for k, r in data["panels"].items():
        u = np.array(r["u"])
        assert abs(u).max() <= 8 and abs(u.cumsum(2)).max() <= 34
        assert abs(np.diff(u, axis=2, prepend=0.)).max() <= 4 and not u[:, :, 17:].any()
        energy = (u*u).sum(-1).cumsum(2)+(np.maximum(abs(u)-4., 0.)**2).sum(-1)
        assert (energy <= energy[:, :1]).all()
        if k in fit.MODES:
            for i, plan in enumerate(data["plans"]):
                for a in range(3):
                    signs = tuple(np.sign(np.array(plan["request"])[:5, a]).astype(int))
                    choices = audit.possible(signs)
                    for sample in u[i, :, :5, a]:
                        assert ((choices == sample).all(axis=1)).any()
    assert bounds["bounce"]["delay"]["possible"] == 0


def test_recompute_summary(data):
    stats = study.summarize(data)
    assert json.loads(study.source.trial.encode(stats)) == json.loads(study.SUMMARY.read_text())
