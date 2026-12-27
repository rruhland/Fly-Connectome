"""CL1766. Paired host phase shifts on identical accepted gap trajectories."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import process_time

from . import desk_pace as study

ROOT = study.ROOT
STEP = 33.28


def jitter(slot):
    return -.64*((slot*2) % 25-12)


def sequence(n, phase=None):
    return [step*STEP+(0 if phase is None else jitter(step+phase)) for step in range(n)]


def forecast(values, y):
    _, learn, fixed = study.local_times(values)
    a, b, c = (study.crossing(t[-3:], y, y[0], 20.) for t in (values, learn, fixed))
    phase = learn[-1]-values[-1]
    return dict(zip(study.MODES, [a, b, c, a+phase, b-phase, 2*a-b], strict=True))


def diff(x):
    return [b-a for a, b in zip(x, x[1:])]


def replay(points):
    source = study.prefix(points)
    stamps = [p.stamp for p in source]
    gaps = [p.gap for p in source[-3:]]
    exact = forecast(sequence(len(source)), gaps)["host"]
    event = study.low_event(points, True)
    label = None if event is None else next(j*STEP for j, p in enumerate(points)
                                            if p.stamp == event["stamp"])
    cases = []
    for phase in range(25):
        z = sequence(len(source), phase)
        error = max(abs(a-b) for a, b in zip(diff(stamps), diff(z), strict=True))
        pred = forecast(z, gaps)
        cases.append(dict(phase=phase, matched=error <= 1., long=max(diff(z[-3:])) > 40,
                          offset=-(z[-1]-(len(z)-1)*STEP),
                          shift=[v-exact for v in pred.values()],
                          low=None if label is None else [v-label for v in pred.values()]))
    possible = [c["offset"] for c in cases if c["matched"]]
    return dict(ideal=exact, low=label, phases=len(possible),
                offsets=[min(possible), max(possible)] if possible else None, cases=cases)


def summary(data):
    result = {}
    for key, subset in (("all", None), ("long", True), ("short", False)):
        table = {}
        for field in ("shift", "low"):
            values = [[r[field] for r in row["cases"] if r[field] is not None
                       and (subset is None or r["long"] == subset)] for row in data]
            avg = [[mean(map(abs, c)) for c in zip(*items)] for items in values if items]
            table[field] = {k: mean(col) for k, col in zip(study.MODES, zip(*avg), strict=True)}
        result[key] = table
    return result


def main():
    trials, digest = study.load()
    rows = [dict(attempt=k, **replay(v)) for k, v in trials.items()]
    stats = summary(rows)
    files = [Path(__file__), Path(study.__file__), Path(study.clock.__file__), ROOT/"PHASE.md"]
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    report = dict(rows=rows, stats=stats, cpu=process_time(), pins={study.DESK: digest, **pins})
    with (ROOT/"phase.json.gz").open("xb") as f:
        f.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
    print(stats)
    print([(r["attempt"], r["phases"], r["offsets"]) for r in rows], report["cpu"])


if __name__ == "__main__":
    main()
