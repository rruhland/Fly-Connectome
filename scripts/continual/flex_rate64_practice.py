"""CL2064 fast paired exposures. Only the evaluator handles grades or room parameters."""
from time import process_time
import numpy as np

from . import flex_rate64_bank as bank, response_expiry50_practice as earlier
from .flex_rate64_bank import motor, TICKS, ROOT, old
from .response_expiry50_practice import practice, c, delivery, live, fast, steering, audit, optical, evidence


def sensor(data):
    """Exactly pair the camera noise and exposure draws on both tools."""
    ix = np.arange(len(data.seed))
    return evidence.draws(data).take(ix-8*((ix//8) % 2))


def play(data, prior, correction, draws, *, verify=False):
    n = len(data.seed)
    world = delivery.sim.Court(data.params, data.kernels)
    drops = fast.d.Drops(data.params, data.delay, data.scale, data.noise)
    side = optical.Empirical(drops, world.start, data.lateral, draws)
    frame = fast.motor.Frame(n, "follow", "side")
    goals = live.coefficients("side")[0]
    grade = practice.Grade(n, TICKS)
    q = np.zeros((n, TICKS+1, 3))
    tape = np.zeros((n, TICKS+1, 5))
    active = np.zeros((n, TICKS), bool)
    ref, step = np.zeros((n, 3)), np.zeros((n, 3))
    full = []
    for k in range(TICKS):
        gap, speed, on, offset, vx, fresh = side.read(k)
        active[:, k] = on
        obs = frame.read(np.zeros(n), offset, vx, on & fresh)
        goal = steering.target(goals, obs, data.state)
        seen = np.rint(q[:, k])
        dq = seen - np.rint(q[:, max(0, k-1)])
        w = motor.modify(correction, prior, data.weights, ref, step, seen, dq, gap, speed)
        step = frame.rates(w, ref, step, seen, dq, gap, speed, goal, on)
        ref = ref+step
        tape[:, k+1, 1:4] = ref
        dense = world.step(tape[:, k+1], dense=True)
        q[:, k+1] = dense[:, -1, 2:5]
        side.record(dense)
        grade.add(dense, on)
        if verify:
            full.append(dense)
    u = tape[:, :, 1:4]
    base = grade.finish(u, q)
    end = np.max((np.arange(TICKS)+1)*active, axis=1)
    held = np.repeat(tape[:, -1:], 15, axis=1)
    extra = world.advance(held)
    joined = np.concatenate([q, extra[:, :, 2:5]], axis=1)
    after = joined[np.arange(n)[:, None], end[:, None]+np.arange(16)]
    coast = np.linalg.norm(np.diff(after, axis=1), axis=2).sum(axis=1)
    # A differentiating score for near misses at impacts 3 and 4.
    later = grade.peaks[:, 2:5]
    quality = (np.clip(later[:, :, 2]/.20, 0., 1.) *
               np.clip(later[:, :, 1]/.055, 0., 1.))
    progress = np.cumprod(quality, axis=1)[:, 1:].sum(axis=1)
    result = np.column_stack([base, end > 0, end, coast, audit.motion(u), audit.motion(q), progress])
    if verify:
        witness = delivery.sim.Court(data.params, data.kernels)
        dense = np.stack(full, axis=1)
        np.testing.assert_array_equal(witness.advance(tape[:, 1:], dense=True), dense)
        np.testing.assert_array_equal(witness.advance(held), extra)
        rows = audit.measured(dense, tape[:, 1:], active, extra)
        for r, lane, v in zip(rows, dense, result, strict=True):
            samples = lane[:r["end"]]
            h = c.contacts(samples)
            gap = old.screen.common_heights(samples, c)
            assert old.screen.streak(h, gap, .045) == v[1]
            assert old.screen.streak(h, gap, .05) == v[2]
            assert r["power"] == v[3]
            np.testing.assert_allclose(v[6:17], [r["active"], r["end"], r["coast"],
                                                *r["issued"], *r["measured"]], atol=1.e-12)
    return result


def pilot():
    t = process_time()
    data = bank.read("pilot")
    params = old.screen.models()["unconditional"]
    draw = sensor(data)
    correction = np.random.default_rng(640055).normal(size=(len(data.seed), motor.DIM))
    value = play(data, params, correction, draw, verify=True)
    batch = np.tile(np.arange(len(data.seed)), 4)
    result = play(data.take(batch), params, correction[batch], draw.take(batch))
    np.testing.assert_array_equal(result, value[batch])
    print("Dense and paired grade verified", len(batch), "CPU", round(process_time()-t, 3))


if __name__ == "__main__":
    pilot()
