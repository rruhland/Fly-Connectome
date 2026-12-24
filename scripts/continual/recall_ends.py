"""CL855. Independent full flights from fixed CL854 histories."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import resource
from time import process_time

from . import response_recall_score as prior, crossed_ends as base, exposure_cache

ROOT = Path("artifacts/cl855_recall_ends")
study = prior.run
SOURCE = study.ROOT / "results.json"
sim, ROLES = study.sim, study.ROLES
HORIZONS = (8, 30)


def child_cpu():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return child.ru_utime + child.ru_stime


def check_source():
    source = json.loads(SOURCE.read_text())
    assert prior.inputs() == source["hashes"]
    return source


def branches(stream):
    """Build priors exclusively from two-second archives, before reading any tail."""
    rows = {}
    for slot in range(2):
        for r in sim.play.read(study.path(stream, slot)):
            key = (r["role"], r["seed"])
            assert key not in rows and r["role"] in study.roles(slot)
            rows[key] = r
    histories = {role: [] for role in ROLES}
    for g, case, packet in study.tasks(stream):
        key, level, angle, j, estimate = case
        for role in ROLES:
            old = rows.pop((role, key["seed"]))
            assert all(old[k] == v for k, v in key.items())
            assert (old["level"], old["angle"], old["offer"], old["estimate"]) == (level, angle, j, estimate)
            assert len(old["prefix"]["prep"]) == 30
            assert [t["i"] for t in old["trace"]] == list(range(-15, 60))
            history = histories[role]
            assert len(history) == (g % 3) * 3 + j
            # Capture the statistics before exposing this row to any continuation.
            histories[role] = history + [study.validate_packets(old)]
            yield g, study.arguments(case, role), packet, history, old
    assert not rows


def path(role, seed, seconds):
    return ROOT / f"{role}-{seed}-{seconds}.json.gz"


def extended(row):
    for seconds in HORIZONS:
        if row["end"] is not None:
            break
        p = path(row["role"], row["seed"], seconds)
        tail = sim.play.read(p)
        current = base.long_offer_score.join(row, tail)
        assert current["trace"][-1]["i"] == seconds * 30 - 1
        assert base.compare(row, current) == tail
        yield seconds, p, current
        row = current


def work(seconds):
    jobs = defaultdict(list)
    for stream in study.STREAMS:
        for g, args, delivery, history, row in branches(stream):
            if row["level"] is None or row["end"] is not None:
                continue
            if seconds == 30:
                _, _, row = next(extended(row))
                if row["end"] is not None:
                    continue
            jobs[row["seed"]].append((g, args, delivery, history, row))
    return sorted(jobs.values(), key=len, reverse=True)


def generate(job):
    import cv2
    cv2.setNumThreads(1)
    seconds, batch = job
    start, child = process_time(), child_cpu()
    group = batch[0][0]
    model = sim.play.desk.residual.fit(sim.play.desk.residual.pairs()[:4], False)
    deliveries = (d for _, _, d, _, _ in batch)
    with (study.view(group), exposure_cache.shared() as stats,
          study.study.control.calibrated_engine(study.SCRIPT, deliveries) as engine):
        for g, args, _, history, old in batch:
            seed, role = old["seed"], old["role"]
            assert g == group and seed == batch[0][-1]["seed"]
            begin = study.bind(engine, g, role, history)
            trial = study.base.issue(args, begin, engine, model, 30 * seconds - 1)
            current = json.loads(json.dumps(trial, allow_nan=False))
            assert old["prefix"] == current["prefix"]
            tail = base.compare(old, current)
            sim.play.save(path(role, seed, seconds), tail)
            print(seed, role, seconds, tail["end"], len(tail["contacts"]), stats.hits, stats.rendered,
                  round(process_time() - start, 2), flush=True)
    return process_time() - start, child_cpu() - child


def run(seconds):
    start = process_time()
    check_source()
    assert seconds in HORIZONS
    jobs = work(seconds)
    if seconds == 8:
        assert sum(map(len, jobs)) == 30
    if jobs:
        with ProcessPoolExecutor(2) as pool:
            times = list(pool.map(generate, [(seconds, batch) for batch in jobs]))
        print("Python CPU", sum(v[0] for v in times) + process_time() - start,
              "child CPU", sum(v[1] for v in times), flush=True)


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]))
