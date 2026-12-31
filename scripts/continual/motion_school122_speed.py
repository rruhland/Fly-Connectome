"""Audit of the measured-response mirror. Does it reproduce individual reversals?"""
import argparse
import json
from pathlib import Path
from time import process_time, process_time_ns


def audit(traces):
    names = ("measured", "predicted", "frozen")
    found = {k: [] for k in names}
    held = {k: [0]*3 for k in names}
    no_write = {k: [0]*3 for k in names}
    intervals = []
    for row in traces:
        if row["id"] < 51:
            continue
        q = row["q"]
        reads = (q, [q[0], *row["estimate"]], [q[0], *row["frozen"]])
        target = row["target"]
        for name, series in zip(names, reads, strict=True):
            step = [[round(b)-round(a) for a, b in zip(l, r, strict=True)]
                    for l, r in zip(series, series[1:])]
            for i in range(1, len(step)):
                hold = target[i] == target[i-1]
                for j, (a, b) in enumerate(zip(step[i-1], step[i], strict=True)):
                    if hold:
                        held[name][j] += abs(b)
                        no_write[name][j] += int(not row["wrote"][i])*abs(b)
                    if min(abs(a), abs(b)) >= 2 and a*b < 0:
                        event = [row["id"], i, j, int(b > 0)]
                        found[name].append(event)
                        if name == "measured":
                            intervals.append(dict(id=row["id"], ms=row["sampled"][i],
                                axis=j, held=hold, wrote=row["wrote"][i],
                                pairs=[[round(s[i][j])-round(s[i-1][j]),
                                        round(s[i+1][j])-round(s[i][j])] for s in reads]))
    assert len(intervals) == 6
    return dict(events=found, held=held, no_write=no_write, measured=intervals)


def measure():
    import numpy as np
    from .motion_school122_panel import fit, Session, active, prior, rehearse
    from .motion_school122_view import traces

    def stats(xs):
        return dict(n=len(xs), milliseconds=(np.quantile(xs, [.5, .95, .99, 1.])/1e6).tolist())

    mirror = Session("table").arm
    rehearse(mirror)  # compile, warm-up. Outside individual timings.
    timings = []
    for tape, row in zip(fit.records(), traces(), strict=True):
        if row["scores"] is None:
            continue
        t = process_time_ns()
        mirror.measure(tape, learn=True)
        scores = rehearse(mirror)
        timings.append(process_time_ns()-t)
        assert scores == row["scores"]
    print("Update and offline practice", stats(timings))
    model = prior.settings()
    actor_times = []
    import gzip
    for i in range(8):
        doc = json.load(gzip.open(fit.ROOT/f"desk-{i}.json.gz"))
        for trial in doc["trials"]:
            entry = trial["roles"]["table"]
            record = trial["paths"][entry["index"]]["record"]
            from .motion_school122_panel import body, weights
            current = body.install(model, weights()[entry["choice"]])
            actor = active.Actor(current, active.Curve(**entry["before"]))
            for s in active.reader.iter_steps(record):
                if not s.receipt:
                    continue
                obs = active.public(s.observation)
                t = process_time_ns()
                prop = actor.predict(obs)
                elapsed = process_time_ns()-t
                if prop.enabled:
                    actor_times.append(elapsed)
                assert prop.enabled == s.observation.active
                assert tuple(x+y for x, y in zip(obs.ref, prop.change)) == s.receipt.issued
                actor.accept(s.receipt)
    print("Active public predictions", stats(actor_times))
    return dict(lessons=stats(timings), prediction=stats(actor_times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    root = Path("artifacts/cl2122_motion_school")
    html = (root/"recordings.html").read_text()
    data = json.loads(html.split("const rows=", 1)[1].split(",names=", 1)[0])
    result = audit(data)
    print(result["events"], result["held"], result["no_write"])
    path = root/"speed.json"
    if args.measure:
        t = process_time()
        timing = measure()
        if not path.exists():
            path.write_text(json.dumps(dict(audit=result, timing=timing, cpu=process_time()-t),
                                       indent=2, allow_nan=False)+"\n")
    assert result == json.loads(path.read_bytes())["audit"]


if __name__ == "__main__":
    main()
