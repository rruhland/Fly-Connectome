"""CL2050. Batched simulation under both body hypotheses including a held interval."""
from time import process_time
import numpy as np

from . import response_rate39_practice as practice, response_rate39_screen as prior
from . import response_smooth43 as motor, response_smooth43_bank as bank
from . import field_rates_score as audit
from .response_rate39_practice import c, delivery, live, fast, steering
from .response_smooth43_bank import TICKS
from . import response_expiry50_view as optical, response_expiry50_sensor as evidence
from .response_expiry50_sensor import ROOT

NAMES = ("reward", "combined", "combined50", "power", "support", "effort", "active", "end",
         "coast", "issued", "ijerk", "inormal", "iturns", "measured", "mjerk", "mnormal", "mturns")


def arm(data, body):
    if body == "train":
        return delivery.sim.Court(data.params, data.kernels)
    if body == "desk":
        return c.Court(data.params)
    raise ValueError("Unsupported arm")


def play(data, body, params, theta, mode="full", *, draws=None, delay=False, trace=False):
    n = len(data.seed)
    world = arm(data, body)
    drops = fast.d.Drops(data.params, data.delay, data.scale, data.noise)
    view = (fast.Side(drops, world.start, data.lateral) if draws is None else
            optical.Empirical(drops, world.start, data.lateral, draws))
    previous = np.zeros(n, int)
    intervals = np.zeros((n, TICKS))
    freshness = np.zeros_like(intervals, bool)
    frame = fast.motor.Frame(n, "follow", "side")
    goals = live.coefficients("side")[0]
    grade = practice.Grade(n, TICKS)
    q = np.zeros((n, TICKS+1, 3))
    tape = np.zeros((n, TICKS+1, 5))
    active = np.zeros((n, TICKS), dtype=bool)
    ref = np.zeros((n, 3))
    step = ref.copy()
    memory = np.zeros(n)
    records = []
    for k in range(TICKS):
        gap, speed, on, offset, vx, fresh = view.read(k)
        if draws is None:
            on &= view.since <= 3
        intervals[:, k] = (k-previous)/30. if draws is None else view.dt
        freshness[:, k] = fresh
        previous = np.where(fresh, k, previous)
        active[:, k] = on
        memory = motor.missing(memory, fresh | ~on)
        obs = frame.read(np.zeros(n), offset, vx, on & fresh)
        goal = steering.target(goals, obs, data.state)
        current = np.rint(q[:, k])
        dq = current-np.rint(q[:, max(0, k-1)])
        signal = np.where(memory == .5, 0., memory) if delay else memory
        w = motor.modify(theta, signal, params, data.weights, ref, step, current, dq, gap, speed, mode)
        step = frame.rates(w, ref, step, current, dq, gap, speed, goal, on)
        ref = ref+step
        tape[:, k+1, 1:4] = ref
        dense = world.step(tape[:, k+1], dense=True)
        q[:, k+1] = dense[:, -1, 2:5]
        view.record(dense)
        grade.add(dense, on)
        if trace:
            records.append(dense)
    u = tape[:, :, 1:4]
    result = grade.finish(u, q)
    extra = world.advance(np.repeat(tape[:, -1:], 15, axis=1))
    all_q = np.concatenate([q, extra[:, :, 2:5]], axis=1)
    end = np.max((np.arange(TICKS)+1)*active, axis=1)
    held = all_q[np.arange(n)[:, None], end[:, None]+np.arange(16)]
    coast = np.linalg.norm(np.diff(held, axis=1), axis=2).sum(axis=1)
    score = np.column_stack([result, end > 0, end, coast, audit.motion(u), audit.motion(q)])
    counts = optical.interval_counts(active, freshness, intervals)
    starts = np.where(active, np.arange(TICKS), TICKS).min(axis=1)
    score = np.column_stack([score, starts, counts])
    if trace:
        return score, tape[:, 1:], active, np.stack(records, axis=1), extra
    return score


def verify(data, body, params, theta, mode, **options):
    values, tape, active, dense, extra = play(data, body, params, theta, mode, trace=True, **options)
    other = arm(data, body)
    np.testing.assert_array_equal(other.advance(tape, dense=True), dense)
    np.testing.assert_array_equal(other.advance(np.repeat(tape[:, -1:], 15, axis=1)), extra)
    rows = audit.measured(dense, tape, active, extra)
    for row, lane, v in zip(rows, dense, values, strict=True):
        stop = row["end"]
        hits = c.contacts(lane[:stop])
        heights = prior.common_heights(lane[:stop], c)
        assert prior.streak(hits, heights, .045) == v[1]
        assert prior.streak(hits, heights, .050) == v[2]
        assert row["power"] == v[3]
        np.testing.assert_allclose(v[6:17], [row["active"], stop, row["coast"],
                                          *row["issued"], *row["measured"]], atol=1.e-12)
    return values


def pilot():
    from . import response_smooth43_practice as old
    start = process_time()
    params = prior.models()["unconditional"]
    theta = np.random.default_rng(500001).normal(size=motor.DIM)
    for body in bank.BODIES:
        data = bank.read("pilot", body)
        output = verify(data, body, params, theta, "full")
        np.testing.assert_array_equal(output[:, :17], old.play(data, body, params, theta))
        observed = verify(data, body, params, theta, "full", draws=evidence.draws(data))
        np.testing.assert_array_equal(observed[:, 17], output[:, 17])
        print("Verified", body, len(data.seed), int(observed[:, 6].sum()))
    print("CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    pilot()
