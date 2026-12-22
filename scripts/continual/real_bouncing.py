"""Reissue CL694 motor commands from public logs. No devices, rendering or writes."""
import json
import os
import sys
from unittest.mock import patch

import numpy as np


def table_memory():
    """Recover CL683 second_pooled from CL651 public traces, without rerunning table vision."""
    if sys.platform == "win32":
        os.environ.setdefault("MUJOCO_GL", "glfw")
    from . import outcome_reuse, shared_moments as body
    from .second_encounter import digest, worker

    source = outcome_reuse.CONTROL
    data = worker._read(source)
    for path, expected in data["pins"].items():
        if digest(path) != expected:
            raise ValueError(f"Table dependency changed: {path}")
    bank = body.prior_map(set())
    _, g, b = bank.prior
    n = count = 0
    games = data["games"][:8]
    if len(games) != 8 or not all(game["complete"] for game in games):
        raise ValueError("Expected eight completed CL651 games")
    for game in games:
        samples = [(obs, u) for point in game["points"]
                   for obs, u in zip(point["obs"], point["actions"], strict=True)]
        for req in game["requests"]:
            if req["history"] != n:
                raise ValueError(f"Unexpected motor history: {n}, {req['history']}")
            joint = body.Joint(bank, "carry")
            start = req["tick"]
            # Same window as follow_games.Player.command. Exclude recovery.
            for (_, x, q, ref), u in samples[start:start + 46]:
                if x is not None and x[4] > 0.85:
                    break
                joint.observe(q, ref, True)
                joint.record(np.array(u[:5]))
            n += joint.n
            count += 1
            bank.prior = joint.full(), joint.gram, joint.rhs
        if game["history"] != n:
            raise ValueError(f"Unexpected final motor history: {n}, {game['history']}")
    # CL683 adds the mean movement increment to the practice prior.
    _, gram, rhs = bank.prior
    gram = g + (gram - g) / count
    rhs = b + (rhs - b) / count
    bank.prior = body.active.solve(gram, rhs), gram, rhs
    return bank, count, n


def replay():
    if not __debug__:
        raise RuntimeError("The archived auditor requires Python assertions enabled")
    bank, strokes, updates = table_memory()
    from . import encounter_repeat as job
    from .second_encounter import audit, digest, proof, worker

    expected = worker._read(job.ROOT / "results.json")
    for path, checksum in expected["pins"].items():
        if digest(path) != checksum:
            raise ValueError(f"CL694 dependency changed: {path}")

    report = {"table_strokes": strokes, "table_updates": updates, "drops": {}}
    # Bind the historical verifier exactly as in encounter_repeat_score.report.
    # The grader compares each issued action before it looks at simulator events.
    with (patch.object(audit, "ROOT", job.ROOT),
          patch.object(audit.job, "build", job.trial.build),
          patch.object(audit.check, "inspect", proof.inspect)):
        for label, role in (("online", "reset"), ("frozen", "frozen"), ("cold", "cold")):
            flights, ticks, writes = [], 0, 0
            for i, row in enumerate(expected["rows"]):
                joint, stats, data = audit.replay(i, role, bank, set())
                if (data["role"] != role or stats["flights"] != row[role]["flights"]
                        or joint.n != row[role]["writes"]):
                    raise ValueError(f"CL694 mismatch for {role} drop {i}")
                flights.append(stats["flights"])
                ticks += len(data["record"]["history"])
                writes += joint.n
            report["drops"][label] = dict(flights=flights, verified_ticks=ticks, motor_updates=writes)
    return report


if __name__ == "__main__":
    sys.setrecursionlimit(6000)
    print(json.dumps(replay(), indent=2))
