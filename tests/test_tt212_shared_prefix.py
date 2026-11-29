"""Exact-input guards for the optional paired native memo."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.experimental import tt212_shared_prefix as t
from scripts.experimental.tt4_transfer_trial import _read


@pytest.fixture
def clinics():
    ready = _read(t.mpc.BANK.with_suffix(".json"))["ready"]
    with t.mpc.centered(ready):
        a, b = [SimpleNamespace(engine=t.OpticalClinic(body=True)) for _ in range(2)]
        counts = Counter()
        memo = t.Memo((a, b), counts)
        if memo.lib is None:
            pytest.skip("Reviewed MuJoCo and optional compiler required")
        try:
            yield a, b, memo, counts, np.repeat([ready], 4, axis=0)[None, :, :]
        finally:
            a.engine.twin.close()
            b.engine.twin.close()


def outputs(arm, goals, initial=0.):
    feedback = np.full((len(goals), 9), initial)
    traces = np.full((len(goals), goals.shape[1], 17), initial)
    rows = arm.engine.trajectories(goals, t.mpc.AIM, 0.35, feedback=feedback, traces=traces)
    return *rows, feedback, traces


def exact(a, b):
    assert tuple(t.bits(x) for x in a) == tuple(t.bits(x) for x in b)
    assert not any(np.shares_memory(x, y) for x, y in zip(a, b, strict=True))


def test_same_native_inputs_reuse_exact_writes_only_once(clinics):
    a, b, memo, counts, goals = clinics
    expected = outputs(b, goals)
    with memo.arm(a, False):
        first = outputs(a, goals)
    with memo.arm(b, True):
        second = outputs(b, goals)
    assert counts["shared_batches"] == counts["shared_candidates"] == 1
    exact(first, second)
    exact(expected, second)
    memo.reset()
    with memo.arm(b, True):
        exact(outputs(b, goals), expected)
    assert counts["shared_batches"] == 1


def test_native_mismatch_in_goal_virtual_plant_or_output_initialization(clinics):
    a, b, memo, counts, goals = clinics
    with memo.arm(a, False):
        outputs(a, goals)
    variants = goals.copy()
    variants[0, 2, 1] += 0.01
    expected_goal = outputs(b, variants)
    expected_initial = outputs(b, goals, initial=1.)
    with memo.arm(b, True):
        exact(outputs(b, variants), expected_goal)
        exact(outputs(b, goals, initial=1.), expected_initial)
    r = b.engine.predict
    exact_q = r.arena.data.qpos[0]
    r.arena.data.qpos[0] += 0.0001
    expected_state = outputs(b, goals)
    with memo.arm(b, True):
        exact(outputs(b, goals), expected_state)
    r.arena.data.qpos[0] = exact_q
    assert memo.same_model(r.model)
    r.model.actuator_forcerange[0, 1] -= 0.25
    assert not memo.same_model(r.model)
    expected_model = outputs(b, goals)
    with memo.arm(b, True):
        exact(outputs(b, goals), expected_model)
    assert counts["shared_batches"] == 0


def test_control_comparison_is_bitwise():
    assert t.bits(np.array([0.])) != t.bits(np.array([-0.]))
