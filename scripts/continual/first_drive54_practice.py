"""CL2054. Common-prefix first proposal interventions with responsive future imagery."""
from functools import lru_cache
from itertools import product
from time import process_time
import numpy as np

from .first_drive54_cues import ROOT, GATES, offers
from .response_expiry50_practice import (practice, prior, bank, c, live, fast, steering, optical,
                                         evidence, TICKS, audit, arm)

GRID = np.array(list(product((-4., 0., 4.), repeat=3)))
COLUMNS = ("reward", "combined", "combined50", "power", "support", "effort", "active", "end",
           "coast", "issued", "ijerk", "inormal", "iturns", "measured", "mjerk", "mnormal", "mturns",
           "rise", "common", "lift", "offset", "contact")


@lru_cache(maxsize=1)
def baseline():
    return prior.models()["unconditional"]


def original(cue, data):
    n = len(cue)
    frame = fast.motor.Frame(n, "follow", "side")
    t, gap, speed, offset, vx, _, _, _, fresh = cue.T
    active = t < TICKS
    obs = frame.read(np.zeros(n), offset, vx, active & (fresh > 0.))
    goal = steering.target(live.coefficients("side")[0], obs, data.state)
    z = np.zeros((n, 3))
    w = practice.rate.modify(baseline(), np.zeros(n), data.weights, z, z, z, z, gap, speed)
    return frame.rates(w, z, z, z, z, gap, speed, goal, active)


class Branch(optical.Empirical):
    def read_after(self, k, cue):
        _, _, on, _, _, fresh = self.read(k)
        start = cue[:, 0]
        before = k < start
        current = k == start
        self.active[before] = False
        self.live[before] = False
        self.active[current] = True
        self.live[current] = True
        for dest, src in zip((self.gap, self.speed, self.offset, self.velocity, self.x, self.age), cue.T[1:7]):
            dest[current] = src[current]
        self.since[current] = 0
        fresh[current] = cue[current, 8] > 0.
        return self.gap, self.speed, self.active, self.offset, self.velocity, fresh, current


def play(data, body, draws, cue, proposal, *, trace=False):
    n = len(cue)
    assert proposal.shape == (n, 3) and (abs(proposal) <= 4.).all()
    assert np.all(proposal == np.rint(proposal))
    world = arm(data, body)
    drops = fast.d.Drops(data.params, data.delay, data.scale, data.noise)
    view = Branch(drops, world.start, data.lateral, draws)
    frame = fast.motor.Frame(n, "follow", "side")
    goals = live.coefficients("side")[0]
    grade = practice.Grade(n, TICKS)
    q = np.zeros((n, TICKS+1, 3))
    tape = np.zeros((n, TICKS+1, 5))
    active = np.zeros((n, TICKS), bool)
    ref = np.zeros((n, 3))
    first = np.zeros(n)
    step = ref.copy()
    records = []
    for k in range(TICKS):
        gap, speed, on, offset, vx, fresh, opening = view.read_after(k, cue)
        active[:, k] = on
        obs = frame.read(np.zeros(n), offset, vx, on & fresh)
        goal = steering.target(goals, obs, data.state)
        current = np.rint(q[:, k])
        dq = current-np.rint(q[:, max(0, k-1)])
        w = practice.rate.modify(baseline(), np.zeros(n), data.weights, ref, step, current, dq, gap, speed)
        step = frame.rates(w, ref, step, current, dq, gap, speed, goal, on)
        # As in the actual CL1992 accept callback, a changed receipt cannot credit a steering shift.
        adjusted = (proposal != step) & opening[:, None]
        frame.center[adjusted] = 0.
        frame.last[adjusted] = 0.
        step[opening] = proposal[opening]
        ref = ref+step
        tape[:, k+1, 1:4] = ref
        dense = world.step(tape[:, k+1], dense=True)
        q[:, k+1] = dense[:, -1, 2:5]
        view.record(dense)
        lanes, when = np.nonzero((dense[:, :, c.NUMBER] == 1.) & (dense[:, :, c.CLOSING] > 0.))
        first[lanes] = dense[lanes, when, c.TIME]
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
    initial = np.where((first*30. <= end)[:, None] & (end[:, None] > 0.), grade.peaks[:, 1], 0.)
    score = np.column_stack([result, end > 0, end, coast, audit.motion(u), audit.motion(q), initial, first])
    assert np.isfinite(score).all()
    if trace:
        return score, tape[:, 1:], active, np.stack(records, axis=1), extra
    return score


def verify(data, body, draws, cue, proposal):
    values, tape, active, dense, extra = play(data, body, draws, cue, proposal, trace=True)
    other = arm(data, body)
    np.testing.assert_array_equal(other.advance(tape, dense=True), dense)
    np.testing.assert_array_equal(other.advance(np.repeat(tape[:, -1:], 15, axis=1)), extra)
    rows = audit.measured(dense, tape, active, extra)
    for i, (row, lane, v) in enumerate(zip(rows, dense, values, strict=True)):
        start, stop = row["start"], row["end"]
        assert start == cue[i, 0]
        if start < TICKS:
            np.testing.assert_array_equal(tape[i, start, 1:4], proposal[i])
        hits = c.contacts(lane[:stop])
        heights = prior.common_heights(lane[:stop], c)
        assert prior.streak(hits, heights, .045) == v[1]
        assert prior.streak(hits, heights, .050) == v[2]
        assert row["power"] == v[3]
        np.testing.assert_allclose(v[6:17], [row["active"], stop, row["coast"],
                                            *row["issued"], *row["measured"]], atol=1.e-12)
        if len(hits) and hits[0, 3]*30. >= start:
            np.testing.assert_allclose(v[[17, 18, 19, 21]],
                                       [hits[0, 1], heights[0][1], hits[0, 0], hits[0, 3]], atol=1.e-10)
    return values


def pilot():
    start = process_time()
    cue = np.load(ROOT/"pilot.npy", allow_pickle=False)
    for body in bank.BODIES:
        data = offers("pilot", body)
        draws = evidence.draws(data)
        for k, gate in enumerate(GATES):
            p = original(cue[:, k], data)
            p[::2] = GRID[np.arange(len(p[::2])) % len(GRID)]
            verify(data, body, draws, cue[:, k], p)
            print("Verified", body, gate, len(p))
    print("CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    pilot()
