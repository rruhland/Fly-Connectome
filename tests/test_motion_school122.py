"""Timing, measurement and session boundaries for offline simulator practice."""
from dataclasses import replace
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import motion_school122 as public
from scripts.continual import motion_school122_panel as panel
from scripts.continual import motion_school122_review as review
from scripts.continual import motion_school122_score as score
from scripts.continual.motion_school122_panel import fit, active, prior


@pytest.fixture(scope="module")
def source():
    with gzip.open(prior.ROOT/"proxy-0.json.gz") as stream:
        return [r["record"] for r in json.load(stream)["groups"]["ready"]]


@pytest.fixture(scope="module")
def example():
    return public.Pathway((0., .033, .066),
        ((0., 0., 0.), (-1., -2., -1.), (-5., -6., -5.)),
        (.008, .040), ((-8., -8., -8.), (-8., -8., -8.)))


@pytest.mark.parametrize("ack", [(.034, .047), (-.002, .052), (float("nan"), .044)])
def test_ack_must_be_inside_prefix(example, ack):
    with pytest.raises(ValueError):
        replace(example, acknowledged=ack)


def test_forecast_uses_receipt_time_and_waits_for_next_attempt(example):
    m = fit.start("table")
    a = m.measure(example, learn=False)
    assert a != m.measure(replace(example, acknowledged=(.017, .040)), learn=False)
    q = ((0.,)*3, (1.,)*3, (9.,)*3)
    assert a == m.measure(replace(example, positions=q), learn=True)
    assert a != m.measure(example, learn=False)
    assert m.response.n == 2
    assert m.updates == 1


def test_later_clock_does_not_select_earlier_forecast(example):
    m = fit.start("table")
    nominal = m.measure(example, learn=False)
    late = m.measure(replace(example, sampled=(0., .033, .080)), learn=False)
    assert nominal == late
    assert m.response.n == 0


def test_pose_held_does_not_erase_response(example):
    m = fit.start("table")
    v = m.measure(example, learn=False)
    assert not np.array_equal(v[0], v[1])
    np.testing.assert_allclose(v, np.asarray(m.kernels())[0, :, :2].T*(-8.), atol=.14)


def test_kernel_grid_predicts_both_directions():
    m = fit.start("calibrated")
    kernel = np.asarray(m.kernels())
    assert kernel.shape == (3, 3, 11)
    assert (kernel[:, :, -1] == kernel[0, :, -1]).all()
    assert np.any(kernel[0] != kernel[1])
    for j in range(11):
        for s in (-1., 1.):
            pred = m.response.predict([(m.delay, (s,)*3)], (j+1)/30.)
            np.testing.assert_allclose(pred, s*kernel[int(s > 0), :, j], atol=1e-13)


def test_controlled_source_and_unavailable_alternative():
    m = prior.settings()
    unchanged = public.install(m, [0.]*36)
    assert m == unchanged
    assert m["prior"] is not unchanged["prior"]
    with pytest.raises(ValueError):
        public.install(m, [float("nan")]*36)


def test_interruption_cannot_teach(source):
    player = panel.Session("table")
    replay = active.replay(source[4], prior.settings(), player.curve)
    assert replay.attempt.partial or not replay.attempt.eligible
    assert player.next(replay) == {}
    assert player.arm.updates == player.choice == 0


def test_kernel_is_only_practice_input(source, monkeypatch):
    seen = []
    def inspect(model):
        seen.append(model.kernels())
        return [0., 0., 0., 1., 0., 0., 0.]
    monkeypatch.setattr(panel, "rehearse", inspect)
    p = panel.Session("table")
    replay = active.replay(source[0], prior.settings(), p.curve)
    path = public.observations(replay.attempt)
    assert path and p.choice == 0
    expected = fit.start("table")
    expected.measure(path, learn=True)
    p.next(replay)
    assert p.choice == 3 and seen == [expected.kernels()]
    # Holding the reference updated the model through the real measurement.
    assert path.sampled[-1] == replay.attempt.steps[-1].observation.time


def test_public_actor_observations(source, monkeypatch):
    old = active.Actor.predict
    checks = []
    def inspect(self, obs, **kw):
        assert obs.home is obs.start is obs.limits is obs.since_activation is None
        assert all(f.point is None and f.processed <= obs.time for f in obs.frames)
        checks.append(obs.time)
        return old(self, obs, **kw)
    monkeypatch.setattr(active.Actor, "predict", inspect)
    model = public.install(prior.settings(), panel.weights()[4])
    active.replay(source[0], model, active.Curve())
    assert len(checks) == len(source[0]["exchanges"])


def test_adverse_timing_only_charges_writes():
    for j in range(8):
        regular = panel.sim.Cadence("ready", j)
        late = panel.Delayed("ready", j)
        assert regular.stages(False) == late.stages(False)
        assert sum(late.stages(True))-sum(regular.stages(True)) == pytest.approx(.009)


def test_paired_score_counts_displaced_pairs():
    def row(i, j, x):
        return dict(i=i, j=j, scores=[x]*3)
    learner = [row(0, 1, 2), row(1, 1, 1)]
    control = [row(0, 1, 1), row(1, 1, 3)]
    r = score.paired(learner, control, lambda a, b: dict(read=1, time=0., measured=3))
    assert r["pair"] == dict(gained=1, lost=1, net=0, omit_best=-1, by_room=[1, -1])
    assert r["total"]["net"] == -1


def test_saved_copies_must_be_plain_files(tmp_path):
    path = tmp_path/"original.json"
    path.write_text("{}")
    (tmp_path/"link.json").symlink_to(path)
    for name in ("../original.json", "link.json", "CON.json"):
        with pytest.raises(ValueError):
            list(review.copies(tmp_path, [name]))


def test_demo_and_local_commits():
    root = Path("artifacts/cl1952_field_receipts/example")
    docs = list(review.copies(root, ["001.json", "002.json", "003.json"]))
    result = review.report(docs)
    assert result["offers"][:1] == review.report(docs[:1])["offers"]
    with pytest.raises(ValueError):
        review.report([docs[0], docs[0]])
    assert result["offers"][0]["total_lessons"] == 1
    assert result["offers"][-1]["practice_episodes"] == 0


def test_saved_timing_and_display_agree():
    html = (fit.ROOT/"recordings.html").read_text()
    readings = json.loads(html.split("const rows=", 1)[1].split(",names=", 1)[0])
    assert len(readings) == 18
    assert sum(len(d["ack"]) for d in readings) == 395
    assert [d["id"] for d in readings if d["scores"] is None] == [45, 55, 58]
    for d, tape in zip(readings, fit.records(), strict=True):
        np.testing.assert_array_equal(np.asarray(tape.sampled)*1000., d["sampled"])
        assert d["after"] == (np.argmax(d["scores"]) if d["scores"] else d["before"])
        np.testing.assert_allclose(np.asarray(d["horizon"])-d["sampled"][:-1], 1000./30.)
    assert "fetch(" not in html and "src=" not in html


def test_viewer_and_review_reproduce_previous_proposals():
    record = json.loads((fit.ROOT/"review.json").read_text())["original"]
    assert review.demo() == record
    assert record["offers"][1]["changed_vs_earlier"] == 12
    for i in (4, 7):
        assert not record["offers"][i]["practice_episodes"]
        assert record["offers"][i]["active_weights"] == record["offers"][i]["next_weights"]


def test_rehearsal_can_change_motor_but_not_training_draws():
    source = panel.bank()
    initial = source.k.copy()
    fixed = panel.rehearse(fit.start("table"))
    warm = panel.rehearse(fit.start("calibrated"))
    assert np.argmax(fixed) != np.argmax(warm)
    assert panel.rehearse(fit.start("table")) == fixed
    np.testing.assert_array_equal(source.k, initial)
