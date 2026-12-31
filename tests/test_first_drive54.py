"""CL2054. First signed contrasts, stopped public prefixes and responsive transfer."""
import json

import numpy as np
import pytest

from scripts.continual import first_drive54 as drive
from scripts.continual import first_drive54_cues as cues
from scripts.continual import first_drive54_fit as fit
from scripts.continual import first_drive54_screen as screen
from scripts.continual import first_drive54_report as report

ROOT = cues.ROOT


def test_paired_action_contrasts_are_local_to_axis():
    grid = np.zeros((4, 28))
    grid[:, 1:] = fit.GRID @ np.array([.015, -.02, .05])
    target = np.broadcast_to(np.array([.3, -.4, 1.]), (4, 3))
    np.testing.assert_allclose(fit.target(grid), target)
    np.testing.assert_allclose(fit.target(grid+np.arange(4)[:, None]), target)


def test_direct_limits_and_absent_intervention():
    data = cues.offers("pilot", "train")
    x = np.load(ROOT/"pilot.npy", allow_pickle=False)[:, 1]
    ref = fit.original(x, data)
    params = screen.models()
    np.testing.assert_array_equal(drive.proposal(None, x[:, 1:], data.state, ref), ref)
    for k in ("learned", "constant", "broken", "later"):
        values = drive.proposal(params[k], x[:, 1:], data.state, ref)
        assert np.max(np.abs(values)) <= 4.
        np.testing.assert_array_equal(values, np.rint(values))
        if k == "constant":
            assert (values == values[:1]).all()
    x[0, 1] = np.nan
    with pytest.raises(ValueError):
        drive.proposal(params["learned"], x[:, 1:], data.state, ref)


def test_stationary_cues_only_start_earlier_or_together():
    for name in cues.SEEDS:
        data = np.load(ROOT/(name+".npy"), allow_pickle=False)
        assert (data[:, 1, 0] <= data[:, 0, 0]).all()
        equal = data[:, 1, 0] == data[:, 0, 0]
        np.testing.assert_array_equal(data[equal, 0], data[equal, 1])
        assert not (data[data[:, :, 0] == 60, 1:]).any()


def test_refit_from_each_observed_contrast():
    samples = []
    sensors = np.load(ROOT/"practice.npy", allow_pickle=False)
    with np.load(ROOT/"fit.npz", allow_pickle=False) as archive:
        for body in fit.bank.BODIES:
            data = fit.offers("practice", body)
            for j, gate in enumerate(fit.GATES):
                cue = sensors[:, j]
                action = fit.original(cue, data)
                key = body+"_"+gate
                np.testing.assert_array_equal(action, archive[key+"_original"])
                scores = archive[key]
                assert scores.shape == (768, 28, 22)
                mask = cue[:, 0] < 60
                samples.append(dict(x=drive.features(cue[:, 1:], data.state, action)[mask],
                                    y=fit.target(fit.advantage(scores, cue))[mask],
                                    later=fit.target(fit.advantage(scores, cue, False))[mask]))
        for key, parameter in fit.fit(samples).items():
            np.testing.assert_array_equal(parameter, archive[key])


@pytest.mark.parametrize("body", ("train", "desk"))
def test_batched_reissue_and_misses(body):
    data = fit.offers("pilot", body)
    cue = np.load(ROOT/"pilot.npy", allow_pickle=False)[:, 0]
    first = np.repeat(fit.GRID[:1], len(cue), 0)
    values = fit.trial.verify(data, body, fit.evidence.draws(data), cue, first)
    assert (values[cue[:, 0] == 60, 1] == 0.).all()
    assert (values[:, 18] <= values[:, 17]).all()


def test_exact_screen_and_paired_condition():
    with np.load(ROOT/"outcomes.npz", allow_pickle=False) as results:
        out = screen.review(results)
    assert out == json.loads((ROOT/"screen.json").read_bytes())
    assert out["paired"]


def test_support_stops_before_any_changed_receipt():
    from scripts.continual import first_drive54_support as support
    audit = support.measure()
    assert json.loads((ROOT/"support.json").read_bytes()) == audit
    for records in audit.values():
        assert records["scores"]["learned"]["compatible"] <= records["n"]
        for row in records["records"]:
            assert row["base"] == row["original"]


@pytest.mark.parametrize("body", ("test", "desk"))
def test_public_history_and_single_opening(body):
    from scripts.continual import first_drive54_live as actor
    data = report.read(body)
    fits = screen.models()
    for history in data["histories"].values():
        for role, (model, update) in actor.ROLES.items():
            for i in range(24):
                memory = actor.live.prior.player("curve")
                for row in history[role][i::24]:
                    assert row["before"] == memory.save()
                    if row["active"]:
                        opening = row["opening"]
                        np.testing.assert_array_equal(opening["state"], memory.estimate().values())
                        x, s, ref = [np.array([opening[k]]) for k in ("cue", "state", "base")]
                        np.testing.assert_array_equal(drive.proposal(fits[model], x, s, ref)[0], opening["proposal"])
                    if row["j"] == 0 and role == "frozen":
                        assert row["command"] == history["learned"][i]["command"]
                    if update:
                        memory = actor.live.prior.advance(memory, {"reading": row["reading"]})
                    assert row["after"] == memory.save()


@pytest.mark.parametrize("body", ("test", "desk"))
def test_keeps_receipt_and_expiry_limits(body):
    record = report.read(body)
    for history in record["histories"].values():
        for rows in history.values():
            for r in rows:
                u = np.array(r["command"])
                assert not u[:r["start"]].any()
                assert not u[:, [0, 4]].any() and np.abs(u).max() <= 34.
                assert not np.diff(u[max(0, r["end"]-1):], axis=0).any()
                speed = np.diff(u[:r["end"]], axis=0, prepend=0.)
                assert (np.abs(speed) <= 8.).all()
                assert (np.abs(np.diff(speed, axis=0, prepend=0.)) <= 4.).all()


def test_exact_read_only_report():
    saved = json.loads((ROOT/"summary.json").read_bytes())
    for k in ("test", "desk"):
        assert report.evaluate(k) == saved["panels"][k]
    assert report.decision(saved["panels"]) == saved["decision"]


def test_stationary_counterpart():
    from scripts.continual import first_drive54_passive as study
    frames = study.stationary()
    assert not frames[:, :, :, study.c.Q].any()
    for name, panel in json.loads((ROOT/"passive.json").read_bytes()).items():
        rows = report.read(name)["histories"]
        for gate in panel:
            assert study.compare(frames, rows[gate]["learned"]) == panel[gate]["learned"]
