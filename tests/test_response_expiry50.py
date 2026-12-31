"""CL2050. Verify cue evidence, optical bootstrap, matched training and controls."""
import json
import numpy as np
import pytest
from scripts.continual import response_expiry50_sensor as cue
from scripts.continual import response_expiry50_screen as screen
from scripts.continual import response_expiry50_report as report
from scripts.continual import response_expiry50_practice as training
from scripts.continual import response_expiry50_prefix as prefix
from scripts.continual import response_smooth43_practice as independent

ROOT = cue.ROOT


def test_input_only_active_public_cues():
    raw = np.load(ROOT/"cues.npy", allow_pickle=False)
    assert raw.shape == (2, 24, 8, 60, 8)
    assert not raw[raw[..., 0] == 0.].any()
    a, b = cue.transitions(raw)
    repeated = (b[:, 0] == 1.) & (b[:, 1] == 0.)
    assert repeated.sum() > 0
    np.testing.assert_allclose(b[repeated, 3], a[repeated, 3]+1./30., atol=1.e-9)
    np.testing.assert_array_equal(b[repeated, 4:], a[repeated, 4:])


def test_validation_rooms_excluded():
    raw = np.load(ROOT/"cues.npy", allow_pickle=False)
    a, b = cue.transitions(raw[:, :16])
    table, _ = cue.tables()
    assert table.shape == (6, 85, 64, 3)
    index = set(tuple(row) for row in b[:, [1, 3, 4]])
    assert all(tuple(row) in index for row in table.reshape(-1, 3))
    assert cue.predict() == json.loads((ROOT/"prediction.json").read_bytes())


@pytest.mark.parametrize("body", ("train", "desk"))
def test_prefix_and_dense_equivalence(body):
    data = screen.bank.read("pilot", body).take(np.arange(24))
    count, active = prefix.verify(data, body)
    assert count >= active > 0
    params, fits = screen.models()
    original = independent.play(data, body, params, fits["independent"])
    x = training.play(data, body, params, fits["independent"])
    np.testing.assert_array_equal(x[:, :17], original)
    y = training.verify(data, body, params, fits["empirical"], "full", delay=True, draws=cue.draws(data))
    np.testing.assert_array_equal(x[:, 17], y[:, 17])
    np.testing.assert_array_equal(y[:, 18], y[:, 20:24].sum(axis=1))


def test_fixed_indices_and_starting_weights():
    with (np.load(ROOT/"fit.npz", allow_pickle=False) as empirical,
          np.load(screen.bank.ROOT/"fit.npz", allow_pickle=False) as legacy):
        assert empirical["draws"].shape == (168, 32)
        np.testing.assert_array_equal(empirical["draws"], legacy["draws"])
        np.testing.assert_array_equal(empirical["means"][0], legacy["means"][0])
        assert not np.array_equal(empirical["params"], legacy["params"])


def test_common_randomness():
    data = screen.bank.read("practice", "train")
    a, b = cue.draws(data), cue.draws(screen.bank.read("practice", "desk"))
    for key, value in vars(a).items():
        np.testing.assert_array_equal(value, vars(b)[key])
    assert np.isfinite(a.residual).all()
    keep = np.isfinite(data.noise)
    np.testing.assert_array_equal(a.residual[keep], data.noise[keep])


def test_independent_optics_match_prior_screen():
    with (np.load(ROOT/"screen-out.npz", allow_pickle=False) as values,
          np.load(screen.bank.ROOT/"screen-out.npz", allow_pickle=False) as old):
        for body in ("train", "desk"):
            for role, mode in (("independent", "full"), ("unconditional", "unconditional")):
                np.testing.assert_array_equal(values[f"{body}-independent-{role}"][:, :17], old[f"{body}_{mode}"])
        assert screen.review(values) == json.loads((ROOT/"screen.json").read_bytes())


@pytest.mark.parametrize("body", ("test", "desk"))
def test_session_memory_from_prior_public_observations(body):
    from scripts.continual import response_expiry50_live as live
    histories, n = report.read(body)
    assert 0 < n <= 192*len(live.ROLES)
    for mode, (role, updates) in live.ROLES.items():
        for i in range(24):
            actor = live.live.prior.player("curve")
            for r in histories[mode][i::24]:
                if r["j"] == 0:
                    assert r["command"] == histories[role][i]["command"]
                assert actor.save() == r["before"]
                if updates:
                    actor = live.live.prior.advance(actor, dict(reading=r["reading"]))
                assert actor.save() == r["after"]


@pytest.mark.parametrize("body", ("test", "desk"))
def test_deferral_requires_a_repeat_and_preserves_limits(body):
    histories, _ = report.read(body)
    for a, b in (("empirical_deferred_frozen", "empirical_frozen"),
                 ("independent_deferred", "independent"), ("empirical_deferred", "empirical")):
        changed = 0
        for x, y in zip(histories[a], histories[b], strict=True):
            if x["before"] != y["before"]:
                continue
            at = report.earlier.grade.divergence(x, y)
            if at is None:
                continue
            changed += 1
            ix = at-x["start"]
            assert .5 in x["repetition"][:ix+1]
            assert x["repetition"][:ix+1] == y["repetition"][:ix+1]
            assert x["observed_pitch"][:at+1] == y["observed_pitch"][:at+1]
        assert changed > 0
    for rows in histories.values():
        for r in rows:
            u = np.array(r["command"])
            assert (np.abs(u) <= 34.).all() and not u[:, [0, 4]].any()
            assert not np.diff(u[max(0, r["end"]-1):], axis=0).any()
            rates = np.diff(u[:r["end"]], axis=0, prepend=0.)
            assert (np.abs(rates) <= 8.).all()
            assert (np.abs(np.diff(rates, axis=0, prepend=0.)) <= 4.).all()


def test_recorded_summary():
    saved = json.loads((ROOT/"summary.json").read_bytes())
    for body, panel in saved["panels"].items():
        assert report.evaluate(body) == panel
    assert report.decision(saved["panels"]) == saved["decision"]


def test_held_refresh_summary():
    from scripts.continual import response_expiry50_check as check
    report = check.diagnostics()
    assert report == json.loads((ROOT/"refresh.json").read_bytes())
    for key in ("fitted", "withheld"):
        r = report[key]
        assert r["fresh"] == sum(r["gaps"])


def test_sensitivity_blocks():
    from scripts.continual import response_expiry50_pool as pool
    data = json.loads((ROOT/"pooled.json").read_bytes())
    for body, panel in data.items():
        assert pool.pooled(body) == panel
        for case in panel.values():
            diff = case["effects"]["combined_2"]
            assert sum(diff["cohort"]) == diff["gained"]-diff["lost"]
            assert case["actor"]["n"] == diff["rooms"]*8
