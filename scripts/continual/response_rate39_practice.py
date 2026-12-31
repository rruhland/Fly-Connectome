"""CL2039. Batched responsive practice. Ground truth stays in the grading function."""
import argparse
from time import process_time
import numpy as np

from . import response_rate39 as rate, response_rate39_bank as bank
from . import edge_return_practice as fast, edge_return_shift as steering
from . import field_court as c
from .response_rate39_bank import delivery, live, ROOT, TICKS


def initial():
    return rate.start(np.load(bank.dev.STATIC, allow_pickle=False)["params"])


class Grade:
    """Retain maxima at all 22 physical samples per step, without storing entire flights."""
    def __init__(self, n, ticks):
        self.peaks = np.zeros((n, ticks+1, 4))
        self.indices = np.arange(n)
        self.z = np.zeros(n)
        self.last = np.zeros(n, dtype=int)

    def add(self, dense, on):
        interval = dense[:, :, c.NUMBER].astype(int)
        clean = (dense[:, :, c.LIVE] != 0.) & on[:, None]
        z = dense[:, :, 14]
        projection = ((dense[:, :, c.BALL]-dense[:, :, c.FACE])*dense[:, :, c.NORMAL]).sum(2)-.026
        prior = (interval == self.last[:, None]) & clean
        idx = self.indices, self.last
        peak = self.peaks[idx]
        rise = z-self.z[:, None]
        peak[:, 0] = np.maximum(peak[:, 0], np.where(prior, rise, 0.).max(axis=1))
        peak[:, 1] = np.maximum(peak[:, 1], np.where(prior, np.minimum(rise, projection), 0.).max(axis=1))
        self.peaks[idx] = peak
        lane, at = np.nonzero(dense[:, :, c.CLOSING] > 0.)
        if len(lane):
            # The physical refractory interval is longer than a reference step.
            assert len(lane) == len(np.unique(lane))
            self.z[lane] = z[lane, at]
            self.last[lane] += 1
            assert np.array_equal(interval[lane, at], self.last[lane])
            valid = (interval[lane] == self.last[lane, None]) & clean[lane]
            rise = z[lane]-self.z[lane, None]
            joint = np.where(valid, np.minimum(rise, projection[lane]), 0.)
            self.peaks[lane, self.last[lane]] = np.column_stack((
                np.where(valid, rise, 0.).max(1), joint.max(1),
                dense[lane, at, c.LIFT], dense[lane, at, c.RADIUS]))

    def finish(self, command, joints):
        absolute, gap, v, r = self.peaks[:, 2:].transpose(2, 0, 1)
        def series(h, minimum):
            return np.cumprod((v > .05) & (h >= minimum), axis=1).sum(1)
        power, strict = series(gap, .045), series(gap, .050)
        # Continuous support at low clearance differentiates near misses.
        support = np.clip((gap-.014)/.046, 0., 1.)*np.clip((v+.015)/.185, 0., 1.)
        smooth = np.cumprod(support*(1.-.26*(r/.076)**2), axis=1).sum(1)
        def cost(a):
            speed = np.diff(a, axis=1)
            acceleration = np.diff(speed, axis=1)
            jerk = np.diff(acceleration, axis=1)
            return (.00007*(speed**2).mean(axis=2).sum(axis=1)
                    +.00019*(jerk**2).mean(axis=2).sum(axis=1))
        effort = cost(command)+cost(joints)
        ordinary = series(absolute, .045)
        value = (power+.55*strict+.20*ordinary+.75*smooth+.45*(power>=1)
                 +1.05*(power>=2)+.40*(power>=3)-effort)
        return np.column_stack([value, power, strict, ordinary, smooth, effort])


def play(data, params, timing, *, trace=False):
    n = len(data.timing)
    world = delivery.sim.Court(data.params, data.kernels)
    view = fast.Side(fast.d.Drops(data.params, data.delay, data.scale, data.noise),
                     world.start, data.lateral)
    frame = fast.motor.Frame(n, "follow", "side")
    goals = live.coefficients("side")[0]
    grade = Grade(n, TICKS)
    q = np.zeros((n, TICKS+1, 3))
    tape = np.zeros((n, TICKS+1, 5))
    ref = np.zeros((n, 3))
    step = ref.copy()
    records = []
    for k in range(TICKS):
        gap, speed, on, offset, vx, fresh = view.read(k)
        obs = frame.read(np.zeros(n), offset, vx, on & fresh)
        goal = steering.target(goals, obs, data.state)
        current = np.rint(q[:, k])
        dq = current-np.rint(q[:, max(0, k-1)])
        w = rate.modify(params, timing, data.weights, ref, step, current, dq, gap, speed)
        step = frame.rates(w, ref, step, current, dq, gap, speed, goal, on)
        ref = ref+step
        tape[:, k+1, 1:4] = ref
        dense = world.step(tape[:, k+1], dense=True)
        q[:, k+1] = dense[:, -1, 2:5]
        view.record(dense)
        grade.add(dense, on)
        if trace:
            records.append((dense, on.copy()))
    result = grade.finish(tape[:, :, 1:4], q)
    if trace:
        return result, tape, q, grade.peaks, tuple(np.stack(x, axis=1) for x in zip(*records))
    return result


def pilot():
    from .pitch_field import common_heights, streak
    data = bank.Bank.read("pilot")
    params = initial()
    first = process_time()
    result, u, q, peaks, (dense, on) = play(data, params, data.timing, trace=True)
    old = delivery.sim.Court(data.params, data.kernels)
    witness = old.advance(u[:, 1:], dense=True)
    np.testing.assert_array_equal(witness, dense)
    for i, samples in enumerate(dense):
        end = max((j+1 for j, active in enumerate(on[i]) if active), default=0)
        hits = c.contacts(samples[:end])
        heights = common_heights(samples[:end], c)
        assert streak(hits, heights, .045) == result[i, 1]
        assert streak(hits, heights, .050) == result[i, 2]
    # Numerical equivalence of batched population trials vs individual cohort blocks.
    p = params+np.random.default_rng(390109).normal(0., .43, (6, rate.DIM))
    data = data.take(np.arange(64))
    t = process_time()
    out = [play(data, v, data.timing) for v in p]
    separate = process_time()-t
    repeated = data.take(np.tile(np.arange(64), len(p)))
    t = process_time()
    batch = play(repeated, np.repeat(p, 64, axis=0), repeated.timing)
    combined = process_time()-t
    np.testing.assert_array_equal(np.vstack(out), batch)
    print("Pilot", len(result), "separate", separate, "batched", combined, "CPU s", process_time()-first)


if __name__ == "__main__":
    pilot()
