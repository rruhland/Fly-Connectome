"""CL836. Finish open first offers from the unchanged CL834 preparation clock."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import complete_offer, crossed_desk as study, long_offer_score

ROOT = Path("artifacts/cl836_crossed_ends")
SOURCE = study.ROOT / "results.json"
OBS = study.ROOT / "observations.json"
sim, ROLES = study.sim, study.ROLES


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tail_path(role, seed, seconds):
    return ROOT / f"{role}-{seed}-{seconds}.json.gz"


def horizons():
    yield 8
    seconds = 30
    while True:
        yield seconds
        seconds *= 2


def check_source():
    data = json.loads(SOURCE.read_text())
    for name, expected in data["hashes"].items():
        assert digest(Path(name)) == expected
    assert digest(study.study.image.ROOT / "results.json") == json.loads(OBS.read_text())["sha256"]
    return data


def cases(g):
    rows = sim.play.read(study.path(g))
    assert len(rows) == 12
    for args, row in zip(study.cases(g), rows, strict=True):
        key, level, angle, j, role, estimate = args
        assert all(row[k] == v for k, v in key.items())
        assert (row["level"], row["angle"], row["offer"], row["role"], row["estimate"]) == (
            level, angle, j, role, estimate)
        assert len(row["prefix"]["prep"]) == 30
        assert [t["i"] for t in row["trace"]] == list(range(-15, 60))
        yield args, row


def tasks():
    check_source()
    batch = [(g, r["role"], r["seed"]) for g in range(6) for _, r in cases(g)
             if r["level"] is not None and r["end"] is None]
    assert [sum(r == k for _, r, _ in batch) for k in ROLES] == [3, 6, 4]
    return batch


def compare(old, new):
    tail = complete_offer.compare(old, new)
    # Only the last rise can have been pending at the earlier cutoff.
    n = len(old["contacts"])
    assert old["contacts"][:-1] == new["contacts"][:max(0, n-1)]
    assert old["end"] is None
    return tail


def extended(row):
    """Join the chronological pieces. Yield each cutoff through termination."""
    for seconds in horizons():
        if row["end"] is not None:
            break
        path = tail_path(row["role"], row["seed"], seconds)
        tail = sim.play.read(path)
        new = long_offer_score.join(row, tail)
        assert new["trace"][-1]["i"] == seconds * 30 - 1
        assert compare(row, new) == tail
        yield seconds, path, new
        row = new


def generate(task):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    g, role, seed = task
    (args, row), = ((a, r) for a, r in cases(g) if r["role"] == role and r["seed"] == seed)
    key, level, angle, _, _, estimate = args
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    with study.view(g), sim.play.engine(study.fixed.SCRIPT) as engine:
        for seconds in horizons():
            prefix = study.study.start(study.policy(engine, role), key, estimate)
            assert row["prefix"] == prefix
            with (study.study.ready.prepared(angle, level, prefix),
                  patch.object(sim.motor.long_offer, "LAST", 30 * seconds - 1)):
                trial = sim.motor.offer(key, role, model, lambda header, obs: engine(None, obs))
            # Normalize tuple-valued landmarks to the representation in the source.
            current = json.loads(json.dumps(trial, allow_nan=False))
            tail = compare(row, current)
            sim.play.save(tail_path(role, seed, seconds), tail)
            print(seed, role, seconds, tail["end"], len(tail["contacts"]),
                  round(process_time() - start, 2), flush=True)
            if tail["end"] is not None:
                break
            row = dict(current, prefix=prefix)
    return process_time() - start


if __name__ == "__main__":
    start = process_time()
    work = tasks()
    with ProcessPoolExecutor(2) as pool:
        total = sum(pool.map(generate, work))
    print("Python CPU", total + process_time() - start)
