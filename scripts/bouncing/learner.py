"""CL694 table-seeded shadow. No motor transport, persistence or simulator."""
from collections import deque
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts.continual.bounce_goal import Goal
from scripts.continual.bounce_mount import Mounted


class CL694:
    def __init__(self):
        from scripts.continual.real_bouncing import table_memory
        sys.setrecursionlimit(max(6000, sys.getrecursionlimit()))
        self.bank, self.strokes, self.updates = table_memory()
        from scripts.continual import achieved_drop as base, second_encounter as trial, wrist_exchange
        self.base, self.trial, self.wrapper = base, trial, wrist_exchange.Earlier
        with np.load(trial.audit.source.split.DATA) as data:
            self.factor, _ = base.response.learn(data)
        self.example = self.verify()

    def build(self, survey):
        return self.trial.build(self.bank, survey, "reset", self.trial.audit.grader.study.build,
                                self.base, self.factor)

    def verify(self):
        """Fail closed unless this exact builder reproduces the archived online drop."""
        archive = Path("artifacts/cl694_encounter_repeat/reset-0.json.gz")
        data = self.trial.worker._read(archive)
        policy = self.wrapper(self.build(data["survey"]))
        step = self.build(data["survey"])
        Goal(step.__self__.player)
        candidate = self.wrapper(step)
        self.goal_example = []
        rows = []
        record = data["record"]
        for (x, q, *_), action in zip(record["history"], record["tape"]["actions"], strict=True):
            u = policy.step(None if x is None else np.array(x), np.array(q))
            g = candidate.step(None if x is None else np.array(x), np.array(q))
            if not np.allclose(u, action[:5], atol=1e-8, rtol=0):
                raise ValueError("CL694 archive check failed")
            if policy.tick % 2:
                rows.append(np.rad2deg(u*self.bank.stride).round(3).tolist())
                self.goal_example.append(np.rad2deg(g*self.bank.stride).round(3).tolist())
        return rows


class Flight:
    """Disposable counterfactual. Never commit inferred responses back to table memory."""
    def __init__(self, model, q, limits, *, goal=False, roll=0.):
        step = model.build({"q": q.copy(), "visible": None})
        bus = step.__self__
        self.player = p = bus.player
        if roll:
            if not goal:
                raise ValueError("The original CL694 comparator keeps its table mount")
            p.arm = Mounted(p.arm,roll)
        self.goal = Goal(p) if goal else None
        self.outside = bool(((q < p.lo) | (q > p.hi)).any())
        # Never clip a measured physical pose to a simulated hard stop.
        bus.limits = bus.limits.copy()
        bus.limits[1:], p.lo, p.hi = limits.T, limits[:, 0], limits[:, 1]
        self.policy = model.wrapper(step)
        for _ in range(3):
            self.policy.step(None, q)
        self.previous = None

    def sample(self, offset, q):
        point = self.player.center + offset + [0., 0., .026]
        v = np.zeros(3) if self.previous is None else 30*(point-self.previous)
        self.previous = point
        self.policy.step(None, q)
        u = self.policy.step(np.r_[point, v, 0.], q)
        if self.policy.stop is not None or not np.isfinite(u).all():
            raise ValueError("Expired CL694 packet")
        return np.rad2deg(u*self.player.stride).round(3).tolist()


class Stream:
    """Resample bracketed measurements to the study clock without duplicating camera frames."""
    def __init__(self, model):
        self.model = model
        self.count = 0
        self.trace = deque(maxlen=90)
        self.goal_trace = deque(maxlen=90)
        self.history = deque(maxlen=500)
        self.reset()

    def reset(self):
        self.last = self.flight = None
        self.roll = None
        self.candidate = self.goal_delta = None
        self.active = False
        self.quiet = 0
        self.velocity = None
        self.delta = None
        self.positions = deque(maxlen=3)

    def clear_traces(self):
        self.trace.clear()
        self.goal_trace.clear()

    def push(self, t, offset, q, limits, metadata=None, *, absolute=False, roll=0.):
        if self.last and (t <= self.last[0] or t-self.last[0] > .075 or roll != self.roll):
            self.reset()
        if self.last is None:
            self.roll = roll
            self.next = t
            self.last = t, offset, q
        last, start, pose = self.last
        while self.next <= t:
            ratio = (self.next-last)/(t-last) if t > last else 1.
            x = start + ratio*(offset-start)
            measured = pose + ratio*(q-pose)
            self.positions.append(x)
            if len(self.positions) == 3:
                self.velocity = float((x[2]-self.positions[0][2])*15)
            # Start the table memories once per drop. A new downswing after
            # an apex is part of the same exchange, not another release.
            falling = self.velocity is not None and self.velocity < -.22
            self.quiet = self.quiet+1 if abs(self.velocity or 0.) < .12 else 0
            if self.quiet >= 8:
                self.active = False
            restart = self.flight is None or (falling and not self.active) or self.flight.policy.tick >= 360
            if restart:
                self.flight = Flight(self.model, measured, limits)
                self.candidate = Flight(self.model, measured, limits, goal=True, roll=roll)
            self.active |= falling
            # A fitted stereo rig measures the ball in the body frame even
            # during motion. Keep the player's original encounter origin.
            relative = x-self.flight.player.center-[0.,0.,.026] if absolute else x
            self.delta = self.flight.sample(relative, measured)
            self.goal_delta = self.candidate.sample(relative, measured)
            self.count += 1
            self.trace.append(self.delta)
            self.goal_trace.append(self.goal_delta)
            self.history.append(dict(t=self.next, source=t, restart=restart, offset=relative.tolist(),
                                     q=measured.tolist(), limits=limits.tolist(), delta=self.delta,
                                     goal_delta=self.goal_delta, roll=roll,
                                     result=time.perf_counter(), observation=metadata))
            self.next += 1/30
        self.last = t, offset, q

    def save(self, now, root=Path("runs/shadow")):
        rows = list(self.history)
        if not rows or now-rows[-1]["t"] > 10:
            raise ValueError("No recent CL694 proposals to save")
        # Include the preceding reset so the first visible step is reproducible.
        resets = [i for i, row in enumerate(rows) if row["restart"]]
        first = max((i for i in resets if rows[i]["t"] <= now-10), default=resets[0])
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{time.time_ns()}.json"
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(version=3, motor_output=False, samples=rows[first:]), f, allow_nan=False)
        return path.as_posix()


def replay(path, model):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    if data["version"] not in (1,2,3) or data["motor_output"] is not False or not data["samples"][0]["restart"]:
        raise ValueError("Expected a shadow recording with an initial reset")
    for i, row in enumerate(data["samples"]):
        q = np.array(row["q"])
        if row["restart"]:
            flight = Flight(model, q, np.array(row["limits"]))
            if data["version"] >= 2:
                roll = row["roll"] if data["version"] == 3 else 0.
                goal = Flight(model, q, np.array(row["limits"]), goal=True, roll=roll)
        if data["version"] == 3 and row["roll"] != roll:
            raise ValueError("Unexpected mount change without reset")
        if flight.sample(np.array(row["offset"]), q) != row["delta"]:
            raise ValueError(f"Proposal mismatch on step {i}")
        if data["version"] >= 2 and goal.sample(np.array(row["offset"]),q) != row["goal_delta"]:
            raise ValueError(f"Goal proposal mismatch on step {i}")
    delays = [1000*(r["result"]-r["source"]) for r in data["samples"]]
    return dict(verified_steps=len(delays), peak_degrees=np.max(np.abs([r["delta"] for r in data["samples"]]), axis=0).tolist(),
                frame_to_result_ms_p50_p95=np.percentile(delays, [50, 95]).round(1).tolist())


if __name__ == "__main__":
    print(json.dumps(replay(sys.argv[1], CL694()), indent=2))
