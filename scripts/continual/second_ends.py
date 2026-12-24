"""CL826. Extend unfinished second offers, preserving each controller and plant."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import (complete_offer, departure_clock, motion_tail, second_drop,
               target_region, tool_update)

ROOT = Path("artifacts/cl826_second_ends")
RUNS = (second_drop, tool_update, departure_clock, motion_tail, target_region)
ROLES = [role for run in RUNS for role in run.ROLES]
sim = second_drop.sim


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def path(role, seed, horizon):
    return ROOT / f"{role}-{seed}-{horizon}.json.gz"


def sources(hashes):
    """Only the original variants from each study. Avoid inherited duplicates."""
    for run in RUNS:
        results = run.ROOT / "results.json"
        hashes[str(results)] = digest(results)
        records = json.loads(results.read_text())
        for group in range(4):
            file = run.path(group)
            hashes[str(file)] = digest(file)
            assert hashes[str(file)] == records["hashes"][str(file)]
            for row in sim.play.read(file):
                assert row["role"] in run.ROLES
                assert row["trace"][-1]["i"] == 59
                yield run, group, row


def jobs():
    result = [(RUNS.index(run), group, row["role"], row["seed"])
              for run, group, row in sources({})
              if row["level"] is not None and row["end"] is None]
    assert len(result) == len(set(result)) == 18
    return result


def case(group, row):
    parent, key, level, angle, j, camera, room = next(
        v for v in second_drop.cases(group) if row["seed"] == v[1]["seed"])
    assert all(row[k] == v for k, v in key.items())
    assert (parent["seed"], level, angle, j) == (
        row["previous"], row["level"], row["angle"], row["offer"])
    assert level is not None and row["end"] is None
    return parent, key, level, camera, room


def controller(run, engine, parent):
    return engine if run is second_drop else tool_update.attach(engine, parent)


def generate(job):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    index, group, role, seed = job
    run = RUNS[index]
    row, = (r for r in sim.play.read(run.path(group)) if (r["role"], r["seed"]) == (role, seed))
    parent, key, level, camera, room = case(group, row)
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    with second_drop.scenes.view(camera, room), sim.play.engine(run.SCRIPT) as engine:
        previous = row
        for horizon in (8, 30):
            step = controller(run, engine, parent)
            with (patch.object(sim.motor.long_offer, "LAST", 30 * horizon - 1),
                  second_drop.continuation(parent, level, role, step) as recovery):
                assert recovery == row["recovery"]
                out = sim.motor.offer(key, role, model, lambda h, obs: step(None, dict(obs=obs)))
            # Camera packets may have tuples before serialization.
            current = json.loads(json.dumps(out, allow_nan=False))
            tail = complete_offer.compare(previous, current)
            sim.play.save(path(role, seed, horizon), tail)
            print(seed, role, horizon, tail["end"], len(tail["contacts"]),
                  round(process_time() - start, 2), flush=True)
            if tail["end"] is not None:
                break
            previous = current
    return process_time() - start


if __name__ == "__main__":
    start = process_time()
    tasks = jobs()
    with ProcessPoolExecutor(2) as pool:
        cpu = sum(pool.map(generate, tasks))
    print("Python CPU", process_time() - start + cpu)
