"""CL1758 follow-up. Where do early updates affect prediction and the next write?"""
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .shape_trial_score import ROOT, run, audit, trial
from .cross_axis import Response


LOCK = "0c4f4f62b44ea3f8361c155906a39ba3bc50cc746c14845445b9442d12b19588"


def decomposition(initial, changed):
    delta = changed - initial
    projection = np.zeros_like(delta)
    projection[:, :3] = delta[:, :3].mean(axis=1, keepdims=True)
    return dict(frozen=initial, updated=changed, projected=initial+projection,
                remainder=changed-projection)


def action(t, body, origin, u, v, model):
    m = t["rateReadout"]
    x = run.fit.input_vector(m["h"], m["speed"], body, m["ratio"], origin, m["ratio"] != .55)
    raw = x @ model
    score = raw + t["recourse"]["extra"] + .32*v - .1*u
    delta = np.clip(np.floor(score+.5), np.maximum(-8, v-m["limit"]),
                    np.minimum(8, v+m["limit"]))
    sent = audit.check.job.law.safe(delta, u, origin)
    if t["visionBound"]["age"] > .120-1/30:
        sent = np.clip(sent, -4, 4)
    return dict(body=body, raw=raw, before_rounding=score, step=sent)


def history(row, initial, actor, model):
    trace = row["trace"]
    start = next(j for j, t in enumerate(trace) if t["started"])
    stop = next((j for j, t in enumerate(trace) if t["stopped"]), len(trace))
    n = min(7, stop-start, len(trace)-1-start)
    assert n > 2
    u = np.array([t["issued"][1:4] for t in trace[start-1:start+n]])/run.STEP
    du = np.diff(u, axis=0)
    q = np.array([t["encoder"] for t in trace[start:start+n+1]])/run.STEP
    dy = np.diff(q, axis=0)
    design = np.lib.stride_tricks.sliding_window_view(np.pad(du, ((7, 0), (0, 0))), 8, axis=0)
    taps = design[:, :, ::-1]
    observer = Response(dict(mean=initial.ravel(), P=4*np.eye(24)), "ordinary")
    for x, y in zip(taps[:2], dy[:2], strict=True):
        observer.update(x*run.STEP, y*run.STEP)
    bank = decomposition(initial, observer.w.reshape(3, 8))
    proposals = {}
    for name, weights in bank.items():
        t = trace[start+2]
        body = weights[:, :3].sum(axis=1)
        move = action(t, body, u[0], u[2]-u[0], du[1], model)
        estimate = np.einsum("ijk,jk->ij", taps[2:], weights)
        residual = estimate-dy[2:]
        proposals[name] = dict(**move, prediction=estimate, increment=abs(residual).mean(axis=1),
                               displacement=abs(np.cumsum(residual, axis=0)).mean(axis=1))
    recorded = proposals["frozen" if actor == "frozen" else "updated"]
    for key in ("body", "raw"):
        np.testing.assert_allclose(recorded[key], t["rateReadout"][key], rtol=0, atol=1.e-10)
    np.testing.assert_array_equal(recorded["step"], du[2])
    for source, alternative in (("frozen", "remainder"), ("updated", "projected")):
        np.testing.assert_array_equal(proposals[source]["step"], proposals[alternative]["step"])
        np.testing.assert_allclose(proposals[source]["body"], proposals[alternative]["body"],
                                   rtol=0, atol=1.e-10)
    return dict(issued=du, measured=dy, proposals=proposals)


def main():
    plan = ROOT/"PREFIX.md"
    assert sha256(plan.read_bytes()).hexdigest() == LOCK
    path = ROOT/"results.json.gz"
    result = json.loads(gzip.decompress(path.read_bytes()))
    model = np.array(json.loads(run.BASE.read_bytes())["models"]["free"]["w"])
    files = [plan, path, run.BASE, Path(__file__), Path(Response.update.__code__.co_filename),
             Path(run.fit.__file__), Path(audit.check.job.law.__file__)]
    records = []
    for item in result["attempts"]:
        sides = {}
        for actor in ("frozen", "shape"):
            f = trial.path(item["index"], actor)
            files.append(f)
            assert sha256(f.read_bytes()).hexdigest() == result["pins"][str(f)]
            row, = audit.read(f)
            sides[actor] = history(row, np.array(item["initial"][actor]).reshape(3, 8), actor, model)
        shared = all(np.array_equal(sides["shape"][key][:2], sides["frozen"][key][:2])
                     for key in ("issued", "measured"))
        if shared:
            for role in ("updated", "frozen"):
                a, b = [v["proposals"][role] for v in sides.values()]
                np.testing.assert_array_equal(a["step"], b["step"])
        records.append(dict(seed=item["seed"], common_prefix=shared, **sides))
    payload = dict(records=records, pins=audit.src.pins(files))
    data = json.dumps(payload, default=lambda x: x.tolist(), separators=(",", ":"), allow_nan=False)
    with (ROOT/"prefix.json.gz").open("xb") as stream:
        stream.write(gzip.compress(data.encode(), mtime=0))


if __name__ == "__main__":
    main()
