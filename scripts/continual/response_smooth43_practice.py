"""CL2043. Batched simulation under both body hypotheses including a held interval."""
from time import process_time
import numpy as np

from . import response_rate39_practice as practice, response_rate39_screen as prior
from . import response_smooth43 as motor, response_smooth43_bank as bank
from . import field_rates_score as audit
from .response_rate39_practice import c, delivery, live, fast, steering
from .response_smooth43_bank import TICKS, ROOT

NAMES = ("reward", "combined", "combined50", "power", "support", "effort", "active", "end",
         "coast", "issued", "ijerk", "inormal", "iturns", "measured", "mjerk", "mnormal", "mturns")


def arm(data, body):
    if body == "train":
        return delivery.sim.Court(data.params, data.kernels)
    if body == "desk":
        return c.Court(data.params)
    raise ValueError("Unsupported arm")


def play(data, body, params, theta, mode="full", *, trace=False):
    n = len(data.seed)
    world = arm(data, body)
    view = fast.Side(fast.d.Drops(data.params, data.delay, data.scale, data.noise),
                     world.start, data.lateral)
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
        on &= view.since <= 3
        active[:, k] = on
        memory = motor.missing(memory, fresh | ~on)
        obs = frame.read(np.zeros(n), offset, vx, on & fresh)
        goal = steering.target(goals, obs, data.state)
        current = np.rint(q[:, k])
        dq = current-np.rint(q[:, max(0, k-1)])
        w = motor.modify(theta, memory, params, data.weights, ref, step, current, dq, gap, speed, mode)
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
    if trace:
        return score, tape[:, 1:], active, np.stack(records, axis=1), extra
    return score


def verify(data, body, params, theta, mode):
    values, tape, active, dense, extra = play(data, body, params, theta, mode, trace=True)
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
        np.testing.assert_allclose(v[6:], [row["active"], stop, row["coast"],
                                          *row["issued"], *row["measured"]], atol=1.e-12)
    return values


def pilot():
    start = process_time()
    params = prior.models()["unconditional"]
    theta = np.random.default_rng(430112).normal(size=motor.DIM)
    for body in bank.BODIES:
        data = bank.read("pilot", body)
        verify(data, body, params, theta, "full")
        print("Verified", body, len(data.seed))
    print("CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    pilot()
