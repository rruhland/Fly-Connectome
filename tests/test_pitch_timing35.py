"""CL2035. Chronological public openings, rate limits and replay audit."""
import gzip
import json
from types import SimpleNamespace as Row
import numpy as np
import pytest

from scripts.continual import pitch_timing35 as motor, pitch_timing35_report as report
from scripts.continual import edge_return


def record():
    records = []
    for j in range(6):
        obs = Row(valid=True, hold=False, resumed=False, time=j/30.,
                  ref=np.array([0., *([4*motor.TICK if j else 0.]*3), 0.]),
                  q=np.array([0., *([motor.TICK*min(4, j+1) if j else 0.]*3), 0.]))
        request = Row(enabled=True, ended=False)
        receipt = Row(valid=True, hold=False, resumed=False, ack=j/30.+.009,
                      issued=np.array([0., *([4*motor.TICK]*3), 0.]))
        records.append((obs, request, receipt))
    kernel = np.minimum(1., np.arange(1., 12.)/4.)
    return records, np.tile(kernel, (2, 3, 1))


def test_first_five_readings_and_causality():
    log, k = record()
    assert motor.first_observation(log[:-1], k) is None
    shift = motor.first_observation(log, k)
    assert 0. < shift <= 1.
    # Later receipts or measurements cannot change an already completed observation.
    log[-1][2].ack = None
    assert motor.first_observation(log+[None], k) == shift


@pytest.mark.parametrize("fault", ("ref", "hold", "late", "interrupt"))
def test_earlier_receipt_is_required(fault):
    log, k = record()
    obs, req, receipt = log[2]
    if fault == "ref":
        obs.ref[1] += motor.TICK
    elif fault == "hold":
        receipt.hold = True
    elif fault == "late":
        receipt.ack = obs.time+.1
    else:
        req.ended = True
    assert motor.first_observation(log, k) is None


def call(frame, motor_goal, ref, rate, lateral=None):
    weights = np.zeros((1, 3, 12))
    weights[0, :, 0] = motor_goal
    q = np.zeros((1, 3))
    return frame.rates(weights, np.array([ref], float), np.array([rate], float), q, q,
                       np.array([.10]), np.array([-.5]),
                       np.array([lateral], float) if lateral is not None else q, np.array([True]))[0]


def test_opening_ends_per_axis():
    f = motor.Frame(1.)
    zero = [0., 0., 0.]
    np.testing.assert_array_equal(call(f, [4., 4., 4.], zero, zero), zero)
    call(f, [2., 2., 2.], zero, [-1., 0., 1.])
    np.testing.assert_array_equal(f.opening[0], [False, True, True])
    np.testing.assert_array_equal(call(f, [3., 3., 3.], zero, zero), [3., 2., 2.])


def test_zero_original_and_braking():
    rng = np.random.default_rng(203560)
    for sign in (0., 1., -1.):
        frame = motor.Frame(sign)
        original = edge_return.Frame(1, "follow", "side")
        ref = np.zeros(3)
        rate = np.zeros(3)
        for _ in range(80):
            goal, lateral = rng.uniform(-20., 20., (2, 3))
            step = call(frame, goal, ref, rate, lateral)
            if sign == 0.:
                np.testing.assert_array_equal(step, call(original, goal, ref, rate, lateral))
                np.testing.assert_array_equal(original.center, frame.center)
            assert max(abs(step)) <= 8 and max(abs(step-rate)) <= 4
            rate = step
            ref += step
            assert max(abs(ref)) <= 34


@pytest.mark.parametrize("body", report.base.BODIES)
def test_match_every_fitted_prefix(body):
    from scripts.continual.pitch_field_timing import window, estimate
    prior = json.loads(gzip.decompress(report.timing.PRIOR.read_bytes()))["kernels"]["same"]
    kernel = np.asarray(prior[:2])
    histories, _ = report.read(body)
    for name, entries in histories.items():
        zero = histories[name.split("_")[0]+"_zero"]
        for original, r in zip(zero, entries, strict=True):
            if r["memory"] is None:
                assert original == r
            if not r["active"]:
                assert r["inferred"] is None
                continue
            given = window(r, kernel)
            if given is not None:
                assert r["inferred"] == pytest.approx(estimate(*given))


def test_negative_result_and_prediction():
    data = json.loads((report.ROOT/"summary.json").read_bytes())
    assert data["decision"] == report.decision(data["panels"])
    assert not data["decision"]["pass_all"]
    measured = data["panels"]["early"]["static"]["timing"]["retained"]
    assert measured["forecast"][0] > measured["forecast"][1]
    assert measured["tracking"][0] < measured["tracking"][1]
