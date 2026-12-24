"""CL855. Verify completed forks without carrying their extra history forward."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import recall_ends as run

ROOT, study, prior = run.ROOT, run.study, run.prior
full = prior.full


def grade(groups):
    common = full.strongest([r for rows in groups.values() for r in rows])
    def subset(field, value):
        return {k: full.summary([r for r in rows if r[field] == value]) for k, rows in groups.items()}
    scores, trimmed = {}, {}
    for k, rows in groups.items():
        assert len({r["seed"] for r in rows}) == len(rows) == 12
        own = full.strongest(rows)
        scores[k] = full.summary(rows)
        trimmed[k] = dict(without_common=full.summary([r for r in rows if r["seed"] != common]),
                          without_best=full.summary([r for r in rows if r["seed"] != own]))
    effects = {k: full.compare(groups["recall"], rows, common)
               for k, rows in groups.items() if k != "recall"}
    return dict(scores=scores, trimmed=trimmed, omitted=common, effects=effects,
                visits=[subset("visit", i) for i in range(3)],
                streams=[subset("stream", i) for i in study.STREAMS],
                tools=dict(rigid=subset("flex", False), flex=subset("flex", True)))


def extend(old, hashes):
    previous = old
    stages = []
    active = run.base.long_offer_score.base.active
    for seconds, p, row in run.extended(old):
        hashes[str(p)] = run.base.digest(p)
        delta = row["trace"][len(previous["trace"]):]
        frames = len(row["detections"]) - len(previous["detections"])
        assert sum(len(t["obs"]["samples"]) for t in delta) == frames
        changes = [i + 1 for i, (a, b) in enumerate(zip(previous["contacts"], row["contacts"]))
                   if active(a) != active(b)]
        stages.append(dict(seconds=seconds, end=row["end"], frames_added=frames,
                           contacts=len(row["contacts"]), amended=changes))
        previous = row
    return previous, stages


def history_digest(history):
    return sha256(json.dumps(history, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify(stream):
    start, child = process_time(), run.child_cpu()
    cases = list(run.branches(stream))
    original = json.loads(run.SOURCE.read_text())
    ids = {role: [] for role in study.ROLES}
    rows, hashes = [], {}
    deliveries = (p for _, _, p, _, _ in cases)
    with study.study.control.calibrated_engine(study.SCRIPT, deliveries) as engine:
        for g, args, _, history, old in cases:
            role, seed = old["role"], old["seed"]
            route = prior.route(old, ids[role].copy())
            assert route == original["routes"][role][seed-85401]
            memory = dict(seed=seed, stream=stream, episodes=len(history), digest=history_digest(history),
                          supported=ids[role].copy())
            if np.any(study.validate_packets(old)["gram"]):
                ids[role].append(seed)

            row, stages = (old, []) if old["level"] is None else extend(old, hashes)
            prior.check_models(row, history)
            study.validate_packets(row)
            last = row["trace"][-1]["i"]
            with study.view(g), patch.object(study.sim.motor.long_offer, "LAST", last):
                view, info = prior.prior.verify(row, *args, study.bind(engine, g, role, history))
            assert memory["digest"] == history_digest(history)
            if row["level"] is None:
                metric = dict(seed=seed, allowed=any(t["started"] for t in view["trace"]),
                              wrote=any(any(t["issued"]) for t in view["trace"]), **info)
                rows.append((role, memory, metric, None, True))
                continue
            metric = full.measure(view, info, g)
            metric.update(stream=stream, visit=g % 3)
            before = original["groups"][role][2*g+old["offer"]]
            assert before["seed"] == seed and before["gate"] == metric["gate"]
            extension = None
            if stages:
                extension = dict(seed=seed, role=role, stages=stages, last_hit=row["contacts"][-1]["time"],
                                 before=full.counts(before), after=full.counts(metric),
                                 two_second_mass=route["last"]["mass"],
                                 terminal_mass=row["trace"][-1]["mass"])
            else:
                assert all(before[k] == value for k, value in metric.items())
            rows.append((role, memory, dict(metric, horizon=(last + 1)/30), extension, False))
    return rows, hashes, process_time() - start, run.child_cpu() - child


def report():
    start = process_time()
    original = run.check_source()
    hashes = dict(original["hashes"])
    for p in (run.SOURCE, ROOT / "PROTOCOL.md", Path(__file__), prior.PLANT,
              Path("scripts/continual/response_recall.cjs"),
              *(Path(mod.__file__) for mod in (run, prior, study, full, run.exposure_cache))):
        hashes[str(p.resolve().relative_to(Path.cwd()))] = run.base.digest(p)
    groups, waits, memories = ({k: [] for k in study.ROLES} for _ in range(3))
    extensions = []
    cpu = children = 0.
    with ProcessPoolExecutor(2) as pool:
        for records, files, elapsed, child in pool.map(verify, study.STREAMS):
            hashes.update(files)
            cpu += elapsed
            children += child
            for role, memory, metric, extension, wait in records:
                memories[role].append(memory)
                (waits if wait else groups)[role].append(metric)
                if extension:
                    extensions.append(extension)
    assert waits == original["waits"] and len(extensions) == 30
    censored = [(k, r["seed"]) for k, rows in groups.items() for r in rows if r["end"] is None]
    result = dict(grade(groups), groups=groups, waits=waits, histories=memories, extensions=extensions,
                  before=original["scores"], censored=censored, hashes=hashes)
    (ROOT / "results.json").write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    for k, score in result["scores"].items():
        print(k, score)
    print("Censored", censored, "Python CPU", cpu + process_time() - start, "child CPU", children)


if __name__ == "__main__":
    report()
