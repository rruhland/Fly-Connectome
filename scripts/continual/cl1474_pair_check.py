"""CL1474. Post-screen generic-shape controls and an independent readout check."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from unittest.mock import patch

import numpy as np

from . import cl1474_pair as trial


def dense(c, g, start, deadlines, state, desired):
    """One joint, dense simultaneous conditioning, via impulse convolution."""
    ref, measured, *recent = state
    last = recent[0]
    base = ref - sum(recent)
    n = len(c)-start

    def outputs(future):
        commands = np.r_[recent[::-1], future]
        dq = np.convolve(commands, g)
        q = base + np.cumsum(dq)[len(recent)-1:len(recent)+n]
        q += (measured-q[0]) * .5**np.arange(n+1)
        return np.ravel([[q[t-start], q[t-start]-q[t-start-1]] for t in deadlines])

    constant = outputs(np.zeros(n))
    operator = np.stack([outputs(row)-constant for row in np.eye(n)]).T
    variance = [.04, .01] * len(deadlines)
    target = desired - constant
    if start:
        # Include the previous write jointly instead of conditioning on it first.
        operator = np.pad(operator, ((1, 0), (1, 0)))
        operator[0, 0] = 1.
        target = np.r_[last, target]
        variance = [.1] + variance
    j = int(start > 0)
    cross = operator @ c[start-j:, start-j:]
    return cross[:, j] @ np.linalg.solve(cross @ operator.T + np.diag(variance), target)


def verify(data):
    random = np.random.default_rng(1474)
    errors = []
    for c in (np.array(data["shape"]), np.array(data["wrong_shape"]), trial.SMOOTH):
        for g in np.array(data["response"]):
            for tick in range(trial.H):
                active = [t for t in trial.DEADLINES if t > tick]
                for size in range(1, len(active)+1):
                    deadlines = active[:size]
                    state = random.uniform(-8., 8., size=2+len(g))
                    request = random.uniform(-6., 6., size=2*size)
                    ref = dense(c, g, tick, deadlines, state, request)
                    fast = trial.gains(c, tick, g, deadlines) @ np.r_[request, state]
                    errors.append(abs(fast-ref))
    assert max(errors) < 1.e-9
    return dict(checks=len(errors), maximum=float(max(errors)))



def cross_change(data):
    """Hold requests fixed. Exchange delay and mechanical response separately."""
    base = trial.Queued
    for i in (1, 3):
        items = [trial.Task(t["id"], np.array(t["goal"]), t["scale"]) for t in data["roster"][i]]
        a = [t for t in items if t.goal.shape[1] == 5]
        b = [t for t in items if t.goal.shape[1] == 3]
        for role in ("paired", "generic"):
            for delay, dynamics in ((False, False), (True, False), (False, True), (True, True)):
                def mechanics(index, axes):
                    # The indexed intervention is confined to the evaluation
                    # environment and never an argument to the controller.
                    arm = base(index if dynamics else i, axes)
                    arm.queue = base(index if delay else i, axes).queue
                    return arm

                with patch.object(trial, "Queued", mechanics):
                    run = trial.history(a, b, i, role, np.array(data["response"]),
                                        {"paired":np.array(data["shape"]), "generic":trial.SMOOTH})
                assert run["table"] == data["rows"][role][i]["table"]
                if delay and dynamics:
                    assert run == data["rows"][role][i]
                counts = []
                for phase in ("bounce", "return"):
                    rows = run[phase]
                    counts.append((sum(r["success"] for r in rows),
                                   round(sum(r["loss"] for r in rows)/len(rows), 3)))
                print("cross", i, role, int(delay), int(dynamics), *counts)


def main():
    start = process_time()
    path = trial.ROOT/"results.json"
    data = json.loads(path.read_bytes())
    for file, digest in data["pins"].items():
        assert sha256(Path(file).read_bytes()).hexdigest() == digest
    print("primary", sha256(path.read_bytes()).hexdigest(), "check", verify(data))
    prior = np.array(data["response"])
    for role in ("paired", "serial", "frozen", "restart", "skip"):
        rows = []
        for i, tasks in enumerate(data["roster"]):
            items = [trial.Task(t["id"], np.array(t["goal"]), t["scale"]) for t in tasks]
            a = [t for t in items if t.goal.shape[1] == 5]
            b = [t for t in items if t.goal.shape[1] == 3]
            rows.append(trial.history(a, b, i, role, prior, {"paired":trial.SMOOTH}))
        if role == "paired":
            assert rows == data["rows"]["generic"]
        for phase in rows[0]:
            main_rows = [r[phase] for r in data["rows"]["generic"]]
            other = [r[phase] for r in rows]
            c = trial.compare(main_rows, other)
            s = trial.summarize(other)
            print(role, phase, s["successes"], round(s["loss"], 4),
                  np.round(s["deadlines"], 4).tolist(), len(c["gains"]), len(c["displaced"]),
                  np.round(c["histories"], 4).tolist(), round(c["omit_best"], 4))
    cross_change(data)
    print("cpu", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
