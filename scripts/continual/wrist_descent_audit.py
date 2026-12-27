"""CL1866. Compare unchanged forecasts under additional controls."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import wrist_descent_early as early
from .wrist_descent_early import ROOT, TRANSFER, NEG, eye, primary

PLAN = ROOT/"AUDIT.md"
LOCK = "39aa67cdfc3f8abd3e3fc5e2ad8a4f98dfcfce7bf63daa1f330a5b4bce25846f"


def history(frames):
    out = []
    for d in frames:
        out.append(eye.available(d))
        if d["gate"]["evidence"]:
            return out
    return None


def paired(cases, samples):
    groups = {}
    for row, s in zip(cases, samples, strict=True):
        panel, seed, kind, frames, _ = row
        if panel in ("slower", "contrast"):
            groups.setdefault((panel, seed), {})[kind] = s[:2], history(frames)
    result = []
    for (panel, seed), group in sorted(groups.items()):
        for first, second in [*(("drop", k) for k in NEG), ("nudge", "swap10")]:
            (a, x), view1 = group[first]
            (b, y), view2 = group[second]
            available = None not in (a, x, b, y)
            result.append(dict(panel=panel, seed=seed, first=first, second=second, available=available,
                               same_input=a == b if available else None,
                               same_both=a == b and x == y if available else None,
                               same_prefix=view1 == view2 if available else None,
                               same_read=view1[-1].read == view2[-1].read if available else None))
    return result


def shifts(lessons, true_weights):
    base, design = zip(*(eye.inputs(c) for c, _ in lessons), strict=True)
    x = np.asarray(design)
    y = np.asarray([eye.relative(mark, c.wrist_rest) for c, mark in lessons])-base
    model = np.asarray([np.linalg.solve(x.T@x+np.eye(x.shape[1]), x.T@np.roll(y, j, axis=0))
                        for j in range(len(lessons))])
    np.testing.assert_allclose(model[0], true_weights, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(model[1], eye.fit(lessons, True), rtol=0., atol=1.e-12)
    return model


def compare(model, tests):
    loss = []
    for c, target in tests:
        baseline, features = eye.inputs(c)
        measured = eye.relative(target, c.wrist_rest)
        loss.append(np.linalg.norm(features@model + baseline-measured, axis=1))
    means = np.mean(loss, axis=0)
    return dict(n=len(tests), actual=means[0], rotated=means[1:],
                below=int((means[1:] < means[0]).sum()), tied_or_below=int((means[1:] <= means[0]).sum()),
                median=np.median(means[1:]))


def calibrations(cases, clearance, initial, original, extension):
    tests = {}
    for name, source in (("first", initial), ("clearance", clearance)):
        for panel in TRANSFER:
            tests[name+"_"+panel] = [(s[0], s[1]) for r, s in zip(cases, source, strict=True)
                                      if r[0] == panel and s[0] and s[1]]
    practice = [(s[0], s[1]) for r, s in zip(cases, clearance, strict=True)
                if r[0] == "practice" and s[0] and s[1] and s[2]["verified"]]
    before = [(s[0], s[1]) for r, s, late in zip(cases, initial, clearance, strict=True)
              if r[0] == "practice" and s[0] and s[1] and late[2] and late[2]["verified"]]
    for_prior = shifts(practice, original["weights"]["prior"])
    for_early = shifts(before, extension["weights"]["early"])
    return {k: {name: compare(fitted, t) for name, t in tests.items()}
            for k, fitted in (("prior", for_prior), ("early", for_early))}


def checks(cases, examples, old, prior):
    # Reuse the same agreement tests with the already reported frozen estimate.
    weights = {k: np.asarray(v) for k, v in old["weights"].items()}
    weights["early"] = weights["frozen"]
    rows = [early.evaluate(r, s, weights) for r, s in zip(cases, examples, strict=True)]
    for a, b in zip(rows, old["rows"], strict=True):
        assert (a["seed"], a["kind"], a["panel"]) == (b["seed"], b["kind"], b["panel"])
        assert a["results"].get("early") == b["results"].get("frozen")
    known = {r["seed"] for r in prior["rows"] if r["panel"] == "recent" and not r["verified"]}
    result = early.total(rows, known)
    return dict(transfer=result["transfer"]["checks"], critical=result["critical"]["checks"],
                hold=result["panels"]["hold"]["checks"], negative=result["negative"]["checks"],
                challenge={k: v["paired"] for k, v in result["challenge"].items()},
                displacement=result["displacement"])


def run():
    start = process_time()
    assert primary.digest(PLAN) == LOCK
    files = {PLAN, Path(__file__)}
    original = primary.read(early.PRIOR, files)
    extension = primary.read(ROOT/"early.json.gz", files)
    for p, h in extension["pins"].items():
        assert primary.digest(Path(p)) == h
        files.add(Path(p))
    cases = list(early.records(files))
    initial = [early.first(r[3]) for r in cases]
    take = [k for k, r in enumerate(cases) if r[0] in (*TRANSFER, "practice")]
    calibration = calibrations([cases[k] for k in take], [primary.extract(cases[k][3]) for k in take],
                               [initial[k] for k in take], original, extension)
    frozen = checks(cases, initial, extension, original)
    pairs = paired(cases, initial)
    pins = {str(p.resolve().relative_to(Path.cwd())): primary.digest(p) for p in files}
    return dict(pins=pins, calibration=calibration, pairs=pairs, frozen=frozen, cpu=process_time()-start)


def main():
    data = run()
    payload = json.dumps(data, default=lambda x: x.tolist(), sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT/"audit.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    print("CPU", data["cpu"])


if __name__ == "__main__":
    main()
