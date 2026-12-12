import copy

import numpy as np
import pytest

from scripts.experimental import tt709_identical_points as R

M = R.M


@pytest.fixture(scope="module")
def opening():
    with M.context(), np.load(M.BANK) as data:
        z = R._read(R.T.path("drive", 1))
        target = R._read(R.T.path("carry", 1))
        yield M.Model(data), z["points"][0], target


def attempt(point, model, memory):
    return R.rebuild(point, point["card"], point["shot"], 0, 0, model, memory)


def test_recovery_matches_independent_learner_and_does_not_mutate_parent(opening):
    model, point, target = opening
    mem = M.Memory("carry", target["start"])
    after, result = attempt(point, model, mem)
    assert R.equivalent(result, target["points"][0])
    assert after.state() == target["end"]
    assert mem.state() == target["start"]


@pytest.mark.parametrize("field", ["eligibility", "command", "schedule", "missing"])
def test_reject_mismatch_without_partial_credit(opening, field):
    model, donor, target = opening
    mem = M.Memory("carry", target["start"])
    point = copy.deepcopy(donor)
    if field == "eligibility":
        point["credit"][1]["eligibility"]["action"] = 0
    elif field == "command":
        t = point["windows"][1]["ticks"][0]["t"]
        point["actions"][t][1] += 1e-12
    elif field == "schedule":
        point["opening_count"] = 4
    else:
        point["windows"].pop()
    assert attempt(point, model, mem) is None
    assert mem.state() == target["start"]
