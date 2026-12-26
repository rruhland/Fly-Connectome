from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual import impact_resolution as experiment
from scripts.continual.impact_resolution_score import classify, contrast, read, report


def test_rotation_at_the_contact_can_reverse_center_speed():
    twist = np.array([3., 0., 0., .4, .1, 0.])
    axis = np.array([0., 1., 0.])
    for shift in (0., .006):
        out = experiment.point_speed(twist, np.array([0., shift, .05]), axis)
        assert out["center"] == pytest.approx(.1)
        assert out["drive"] == pytest.approx(-.05)


@pytest.mark.parametrize("sign", [1, -1])
def test_reversal_and_attenuation_are_separate(sign):
    def score(eight, sixteen, swap):
        return classify({"1":.4*sign, "8":eight*sign, "16":sixteen*sign, "swap":swap*sign})
    assert score(.3, .2, -.2)["robust"]
    assert not score(.3, -.2, -.2)["robust"]
    assert not score(.1, .1, .1)["sensitive"]
    assert not score(.1, .21, -.3)["sensitive"]
    assert score(.1, -.1, -.1)["sensitive"]


def test_pinned_active_and_isolated_shots():
    scores = read()
    assert len(scores["records"]) == 12
    assert all(r["legal"][0] != r["legal"][1] for r in scores["records"] if r["height"] == 0.)


def test_reject_missing_launch_and_uncontrolled_drive():
    rows = json.loads((experiment.ROOT/"results.json").read_text())["rows"]
    with pytest.raises(AssertionError):
        report(rows[:-1]+rows[:1])
    row = deepcopy(rows[0])
    row["carry"]["swap"]["first"]["drive"] += .01
    with pytest.raises(AssertionError):
        contrast(row)


def test_signed_accounting_recovers_known_drive_and_tangent():
    from scripts.continual.impact_resolution_score import account
    def stroke(u):
        return dict(first=dict(axis=[0., 1., 0.], incoming=[0., -3., 0.], drive=u),
                    exit=[0., -3.+1.5*(3.+u), u])
    parts = account(stroke(.8), stroke(.4))
    np.testing.assert_allclose(parts["drive"], [0., .6, 0.])
    np.testing.assert_allclose(parts["tangent"], [0., 0., .4])
    np.testing.assert_allclose(parts["response"], 0., atol=1e-12)
    np.testing.assert_allclose(parts["orientation"], 0.)


def test_panel_criterion_and_projection_agreement():
    panel = read()
    assert panel["agreement"]["1"] == 24
    assert panel["nominal"] == dict(robust=0, reversed_by_depth=4, sensitive=4)
    records = panel["records"]
    assert all(r["projected"]["8"] == r["projected"]["16"] for r in records)
    assert all(r["up"][k] > 0 for r in records for k in ("8", "16"))
    for r in records:
        if r["height"] == 0:
            assert r["projected"]["swap"] == r["legal"][::-1]
