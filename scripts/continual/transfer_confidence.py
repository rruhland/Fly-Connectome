"""CL002. Separate the prior response from the strength of prior evidence."""
from copy import deepcopy
import json
import numpy as np

from . import response_screen as screen
from .joint_response import Response


def quantize(q):
    unit = np.pi / 2048
    return np.rint(q / unit) * unit


def local(model):
    return Response(weights=model.weights.copy(), inverse=np.tile(np.eye(2) / .01**2, (5, 1, 1)))


def table_probe(archive, encoder):
    seen, probes = set(), []
    for i in range(14, 34):
        launch, q, ref = archive[i]
        if launch not in seen:
            seen.add(launch)
            probes.append((ref[:, :3], encoder(q[1:, 3]) - encoder(q[0, 3])))

    def measure(model):
        return float(1000 * np.mean([np.abs(model.contrasts(cmd) - effect) for cmd, effect in probes]))
    return measure


def release(letter, prior, encoder, probe):
    d = screen.read(screen.ROOT / f"tt2342_depth_slide/A{letter}-slide.json.gz")
    q, ref = (np.array([r[i][:5] for r in d["history"]]) for i in (1, 2))
    cmd = screen.targets(q, ref, d["trial"]["actions"], d["limits"])
    q = encoder(q)
    learners = dict(local=local(prior), pooled=deepcopy(prior), cold_local=local(Response()),
                    cold=Response(), frozen=prior)
    rows = []
    for i in range(1, len(cmd)):
        if np.max(np.abs(cmd[i] - ref[i])) <= .001:
            continue
        inputs = (q[i-1], q[i], cmd[i])
        predictions = {k: m.predict(*inputs)[0] for k, m in learners.items()}
        predictions.update(inertia=q[i] - q[i-1], zero=0.)
        rows.append(screen.errors(predictions, q[i+1] - q[i]))
        for name, m in learners.items():
            if name != "frozen":
                m.observe(*inputs, q[i+1])
        if len(rows) == 60:
            break
    assert len(rows) > 5
    return dict(release="A" + letter, n=len(rows), first=rows[0], early=screen.average(rows[:5]),
                later=screen.average(rows[5:]), full=screen.average(rows),
                revisit={name: probe(m) for name, m in learners.items()})


def evaluate(archive, encoder):
    prior = screen.source(encoder)[0]["carry"]
    probe = table_probe(archive, encoder)
    before = probe(prior)
    rows = [release(k, prior, encoder, probe) for k in "ABCDEFGH"]
    assert probe(prior) == before
    result = {key: screen.average([r[key] for r in rows])
              for key in ("first", "early", "later", "full", "revisit")}
    retention = result["revisit"]["local"] / before - 1
    passed = retention <= .05 and result["early"]["local"] <= result["early"]["cold_local"]
    gains = {}
    for key in ("frozen", "pooled", "cold_local"):
        difference = np.array([r["later"][key] - r["later"]["local"] for r in rows])
        fraction = float(difference.mean() / result["later"][key])
        without_best = float((difference.sum() - difference.max()) / (len(rows) - 1))
        gains[key] = dict(fraction=fraction, without_best=without_best)
        passed &= without_best > 0 and (fraction >= .10 if key != "cold_local" else fraction > 0)
    result.update(table_before=before, table_regression=retention, gains=gains, passed=passed, rows=rows)
    return result


def run():
    archive = screen.cases()
    return {k: evaluate(archive, encoder) for k, encoder in (("native", np.asarray), ("rounded", quantize))}


if __name__ == "__main__":
    report = run()
    path = screen.ROOT / "cl002_transfer_confidence/results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for k, panel in report.items():
        print(k, [r["n"] for r in panel["rows"]])
        for key, val in panel.items():
            if key != "rows":
                print(key, val)
