"""CL847. Finish the five CL845 arms under their exact assigned delays."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

from . import clock_replication_score as prior, crossed_ends as base

ROOT = Path("artifacts/cl847_clock_ends")
study = prior.study
sim, ROLES = study.sim, study.ROLES
HORIZONS = (8, 30)


def check_source():
    source = json.loads(prior.RESULT.read_text())
    for p, h in source["hashes"].items():
        assert base.digest(Path(p)) == h
    assert prior.check_history(sim.play.read(study.CAL)) == source["errors"]
    return source


def cases(g):
    rows = sim.play.read(study.path(g))
    assert len(rows) == 20
    for row, (args, delivery) in zip(rows, study.packets(g), strict=True):
        key, level, angle, j, role, estimate = args
        assert all(row[k] == v for k, v in key.items())
        assert (row["level"], row["angle"], row["offer"], row["role"], row["estimate"]) == (
            level, angle, j, role, estimate)
        assert len(row["prefix"]["prep"]) == 30
        assert [t["i"] for t in row["trace"]] == list(range(-15, 60))
        if role == "body":
            prefix = row["prefix"]
        assert row["prefix"] == prefix
        yield row, args, delivery


def tasks():
    return [(g, row["role"], row["seed"]) for g in study.SETTINGS for row, _, _ in cases(g)
            if row["level"] is not None and row["end"] is None]


def path(role, seed, seconds):
    return ROOT / f"{role}-{seed}-{seconds}.json.gz"


def extended(row):
    for seconds in HORIZONS:
        if row["end"] is not None:
            break
        p = path(row["role"], row["seed"], seconds)
        tail = sim.play.read(p)
        new = base.long_offer_score.join(row, tail)
        assert new["trace"][-1]["i"] == 30 * seconds - 1
        assert base.compare(row, new) == tail
        yield seconds, p, new
        row = new


def generate(task):
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    g, role, seed = task
    (row, args, delivery), = (c for c in cases(g) if c[0]["seed"] == seed and c[0]["role"] == role)
    key, level, angle, _, _, estimate = args
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    with study.view(g):
        for seconds in HORIZONS:
            with study.control.calibrated_engine(study.control.SCRIPT, iter([delivery])) as engine:
                prefix = study.panel.study.start(study.panel.policy(engine, role), key, estimate)
                assert prefix == row["prefix"]
                with (study.panel.study.ready.prepared(angle, level, prefix),
                      patch.object(sim.motor.long_offer, "LAST", 30 * seconds - 1)):
                    trial = sim.motor.offer(key, role, model, lambda header, obs: engine(None, obs))
            current = json.loads(json.dumps(trial, allow_nan=False))
            tail = base.compare(row, current)
            sim.play.save(path(role, seed, seconds), tail)
            print(seed, role, seconds, tail["end"], len(tail["contacts"]),
                  round(process_time() - start, 2), flush=True)
            if tail["end"] is not None:
                break
            row = dict(current, prefix=prefix)
    return process_time() - start


if __name__ == "__main__":
    start = process_time()
    check_source()
    work = tasks()
    assert len(work) == 20
    with ProcessPoolExecutor(3) as pool:
        total = sum(pool.map(generate, work))
    print("Python CPU", total + process_time() - start)
