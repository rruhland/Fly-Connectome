"""Conditional forecasts of later host timestamps, in recorded camera order."""
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import process_time

from . import desk_pace as study, desk_pace_phase as phase

ROOT = study.ROOT


def issue(stamps, horizon):
    """Consume only the stamps up to the optical revision."""
    history = phase.diff(stamps)
    options = []
    for i in range(25):
        proposed = phase.sequence(len(stamps)+horizon, i)
        if max(abs(a-b) for a, b in zip(history, phase.diff(proposed))) <= 1.:
            future = proposed[len(stamps):]
            options.append([stamps[-1]+t-proposed[len(stamps)-1] for t in future])
    if not options:
        raise ValueError("Unmatched prefix")
    rate = study.local_times(stamps)[0]
    forecasts = {name: [stamps[-1]+(j+1)*step for j in range(horizon)]
                 for name, step in (("short", 32.), ("fixed", study.clock.TICK), ("period", rate))}
    forecasts["slots"] = list(map(median, zip(*options)))
    return forecasts, options


def evaluate(points):
    receipt = study.prefix(points)[-1].read
    n = sum(p.read <= receipt for p in points)
    assert points[n-1].read < points[n].read
    stamps = [p.stamp for p in points[:n]]
    pred, choices = issue(stamps, 10)
    obs = [p.stamp for p in points[n:n+10]]
    event = study.low_event(points, True)
    idx = obs.index(event["stamp"]) if event and event["stamp"] in obs else None
    error = {k: [a-b for a, b in zip(seq, obs)] for k, seq in pred.items()}
    def intervals(t):
        return phase.diff([stamps[-1], *t])
    supported = [all(abs(a-b) <= 1 for a, b in zip(intervals(seq), intervals(obs))) for seq in choices]
    return dict(n=len(obs), anchor=stamps[-1], accepted_low_index=idx, err=error,
                prefix_choices=len(choices), survive=sum(supported))


def main():
    groups, pin = study.load()
    rows = [dict(attempt=k, **evaluate(v)) for k, v in groups.items()]
    stats = {}
    for key in rows[0]["err"]:
        errors = [e for r in rows for e in r["err"][key]]
        low = [r["err"][key][r["accepted_low_index"]] for r in rows if r["accepted_low_index"] is not None]
        stats[key] = dict(n=len(errors), mae=mean(map(abs, errors)), worst=max(map(abs, errors)),
                          low_n=len(low), low_mae=mean(map(abs, low)))
    files = [Path(__file__), Path(study.__file__), Path(study.clock.__file__),
             Path(phase.__file__), ROOT/"DELIVERY.md"]
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    report = dict(rows=rows, stats=stats, cpu=process_time(), pins={study.DESK: pin, **pins})
    with (ROOT/"delivery.json").open("x") as f:
        json.dump(report, f, allow_nan=False)
        f.write("\n")
    print(stats, [(r["attempt"], r["n"], r["survive"]) for r in rows], report["cpu"])


if __name__ == "__main__":
    main()
