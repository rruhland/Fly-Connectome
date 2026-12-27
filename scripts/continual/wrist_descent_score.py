"""CL1866. Separate offline evaluation from the target-blind prediction."""
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median
from time import process_time

import numpy as np

from . import release_identity, wrist_descent as eye

BASE = Path("artifacts")
ROOT = BASE/"cl1866_wrist_descent"
PLAN = ROOT/"PROTOCOL.md"
LOCK = "68deb51dc37f33694d567a733466c1155898cf5df9c740b735d4dec1afbcd61b"
POS = ("drop", "retreat", "nudge", "occluded")
NEG = ("still", "carry", "gravity", "hidden", "slip", "near", "swap10", "swap30", "swap50", "swap70")
DIRECTIONS = dict(left=(-1, 0), right=(1, 0), up=(0, -1), down=(0, 1))
SOURCES = ("wrist", "side", "both")
ROLES = ("prior", "early6", "early24", "scrambled", "local", "vertical", "shared")
TRANSFER = ("varied", "recent")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, files):
    files.add(path)
    return json.loads(gzip.decompress(path.read_bytes()))


def load(files):
    for name, size, n, start, path in (
        ("practice", 48, 4, 181301, BASE/"cl1813_repeat_land"),
        ("varied", 24, 0, 182001, BASE/"cl1820_context_reuse/varied-reset-0"),
        ("recent", 24, 4, 186301, BASE/"cl1863_arc_choice/landing"),
    ):
        for j in range(size+n):
            folder = path/str(j//24) if name == "practice" else path
            mode = "active" if j < size else "select"
            i = j % 24 if j < size else 24+j-size
            row, = read(folder/f"{mode}-{i}.json.gz", files)
            assert row["seed"] == start+j
            deadline = row["contacts"][0]["time"] if row["contacts"] else None
            yield name if j < size else "hold", row["seed"], "drop" if j < size else "hold", row["detections"], deadline
    for i in range(8):
        rows = read(BASE/f"cl1423_wrist_queue/part-{i}.json.gz", files)
        assert tuple(r["kind"] for r in rows) == POS+NEG+("swap0",)
        assert rows[0]["frames"] == rows[-1]["frames"]
        for r in rows[:-1]:
            yield "slower", r["seed"], r["kind"], r["frames"], r["deadline"]


def extract(frames):
    """Freeze the first public opportunity even if the target is missing."""
    earlier = []
    for frame in frames:
        gate = frame["gate"]
        if not gate["allowed"]:
            earlier.append(eye.available(frame))
            continue
        assert gate["evidence"] and gate["clearance"] > .1
        hand = frame.get("wrist")
        ctx, why = eye.prepare(earlier, gate["read"], gate["stamp"], frame["ball"],
                               hand["stamp"] if hand else None)
        return ctx, eye.mark(hand["ball"]) if hand else None, gate, why
    return None, None, None, "no_clearance"


def models(practice):
    def examples(n):
        return [(c, mark) for c, mark, gate, _ in practice[:n] if c and mark and gate["verified"]]
    all_pairs = examples(48)
    weights = dict(prior=eye.fit(all_pairs), early6=eye.fit(examples(6)), early24=eye.fit(examples(24)),
                   scrambled=eye.fit(all_pairs, scramble=True))
    return weights, [len(examples(n)) for n in (6, 24, 48)]


def predictions(c, weights):
    values = {k: eye.predict(c, v) for k, v in weights.items()}
    values["local"] = eye.predict(c)
    values["vertical"] = np.array([0., values["local"][1]])
    values["shared"] = eye.predict(c, weights["prior"], c.side_at-c.wrist_at)
    assert tuple(values) == ROLES
    return values


def evaluate(row, example, weights):
    panel, seed, kind, _, deadline = row
    ctx, mark, gate, why = example
    read = gate["read"] if gate else None
    lead = (deadline-read)*1.e3 if deadline is not None and read is not None else None
    out = dict(panel=panel, seed=seed, kind=kind, read=read, lead_ms=lead,
               status=why, verified=bool(gate and gate["verified"]), results={})
    if ctx is None or mark is None:
        if ctx is not None:
            out["status"] = "no_target"
        return out
    forecasts = predictions(ctx, weights)
    seen = eye.relative(mark, ctx.wrist_rest)
    out.update(side_at=ctx.side_at, wrist_at=ctx.wrist_at, before=len(ctx.prior), actual=seen,
               side=eye.relative(ctx.side, ctx.side_rest), estimates=forecasts,
               radius=ctx.wrist_rest[2], lag_ms=(ctx.wrist_at-ctx.side_at)*1000.,
               wrist_step_ms=1000*(ctx.wrist_at-ctx.prior[-1][0]) if ctx.prior else None,
               continuity=gate["continuity"], results={k: eye.mismatch(p, seen) for k, p in forecasts.items()})
    return out


def shifts(ctx, seen, weights):
    out = {}
    for name in SOURCES:
        tests = out[name] = {}
        for direction, xy in DIRECTIONS.items():
            u, v, r = ctx.side
            delta = ctx.side_rest[2]*np.asarray(xy) if name != "wrist" else np.zeros(2)
            changed = replace(ctx, side=(u+delta[0], v+delta[1], r))
            actual = seen+np.asarray(xy) if name != "side" else seen
            if changed.side[1] <= changed.side_rest[1]:
                tests[direction] = None
            else:
                tests[direction] = eye.mismatch(eye.predict(changed, weights), actual)
    return out


def challenge(rows, contexts, weights):
    for name in TRANSFER:
        matched = [(r, c) for r, c in zip(rows, contexts, strict=True)
                   if r["panel"] == name and r["results"]]
        for (r, c), (other, _) in zip(matched, matched[1:]+matched[:1], strict=True):
            seen, expected = r["actual"], r["estimates"]["prior"]
            r["shifts"] = shifts(c, seen, weights)
            r["swap"] = dict(seed=other["seed"], separation=eye.mismatch(seen, other["actual"]),
                             error=eye.mismatch(expected, other["actual"]))
            r["stress"] = dict(earlier=eye.mismatch(eye.predict(c, weights, -.008), seen),
                               later=eye.mismatch(eye.predict(c, weights, .008), seen),
                               previous=eye.mismatch(eye.predict(replace(c, prior=c.prior[:-1]), weights), seen),
                               hidden=eye.mismatch(expected, None))


def errors(values):
    z = [v for v in values if v is not None]
    return dict(n=len(z), within=sum(v <= eye.RADIUS for v in z), mean=mean(z) if z else None,
                median=median(z) if z else None, worst=max(z) if z else None)


def summarize(rows):
    observed = [r for r in rows if r["results"]]
    ok = [r for r in observed if r["results"]["prior"] <= eye.RADIUS]
    return dict(n=len(rows), verified=sum(r["verified"] for r in rows),
                opportunities=sum(r["read"] is not None for r in rows),
                counts={v: sum(r["status"] == v for r in rows) for v in sorted({r["status"] for r in rows})},
                also_verified=sum(r["verified"] for r in ok),
                timely=sum(r["lead_ms"] is not None and r["lead_ms"] > 0 for r in ok),
                whole_read=sum(r["lead_ms"] is not None and r["lead_ms"] >= 1000./30-1.e-9 for r in ok),
                results={k: errors([r["results"][k] for r in observed]) for k in ROLES})


def perturbation(rows):
    valid = [r for r in rows if "shifts" in r]
    clean = [r for r in valid if r["results"]["prior"] <= eye.RADIUS]
    report = {}
    for k in SOURCES:
        all_errors = [e for r in clean for e in r["shifts"][k].values()]
        report[k] = dict(tested=len(all_errors), detected=sum(e is not None and e > eye.RADIUS for e in all_errors),
                         **errors(all_errors), by_direction={j: errors([r["shifts"][k][j] for r in clean])
                                                             for j in DIRECTIONS})
    return dict(clean=len(clean), shifts=report, swap=errors([r["swap"]["error"] for r in clean]),
                far_swap=errors([r["swap"]["error"] for r in clean if r["swap"]["separation"] >= .5]),
                stress={j: errors([r["stress"][j] for r in valid]) for j in ("earlier", "later", "previous", "hidden")})


def total(rows):
    panels = {p: summarize([r for r in rows if r["panel"] == p]) for p in ("practice", "hold", *TRANSFER)}
    challenge_rows = [r for r in rows if r["panel"] == "slower"]
    rendered = {k: summarize([r for r in challenge_rows if r["kind"] in labels])
                for k, labels in [("positive", POS), ("negative", NEG), *((k, (k,)) for k in POS+NEG)]}
    transfer = [r for r in rows if r["panel"] in TRANSFER]
    critical = [r for r in transfer if r["panel"] == "recent" and not r["verified"]]
    assert [r["seed"] for r in critical] == [186305, 186306, 186314, 186321, 186324]
    difficult = summarize(critical)
    stress = perturbation(transfer)
    tests = [panels[k]["results"] for k in TRANSFER]
    learned = all(d["prior"]["mean"] < d[k]["mean"] and d["prior"]["within"] >= d[k]["within"]
                  for d in tests for k in ("local", "scrambled"))
    identity = (difficult["results"]["prior"]["within"] == 5 and
                all(d["prior"]["within"] >= .9*d["prior"]["n"] for d in tests) and
                all(x["tested"] and x["detected"] >= .9*x["tested"] for x in stress["shifts"].values()) and
                rendered["negative"]["results"]["prior"]["within"] == 0)
    return dict(panels=panels, rendered=rendered, critical=difficult, stress=stress, learned=learned, identity=identity)


def run():
    start = process_time()
    assert digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), Path(eye.__file__), Path(release_identity.__file__)}
    cases = list(load(files))
    assert len(cases) == 48+24+24+8+112
    examples = [extract(d) for _, _, _, d, _ in cases]
    practice = [x for x, case in zip(examples, cases, strict=True) if case[0] == "practice"]
    weights, support = models(practice)
    rows = [evaluate(r, e, weights) for r, e in zip(cases, examples, strict=True)]
    challenge(rows, [x[0] for x in examples], weights["prior"])
    summary = total(rows)
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}
    return dict(rows=rows, summary=summary, weights=weights, support=support, pins=pins, cpu=process_time()-start)


def main():
    data = run()
    payload = json.dumps(data, default=lambda x: x.tolist(), sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    print("Lessons", data["support"], "prior", data["summary"]["learned"],
          "identity", data["summary"]["identity"], "CPU", data["cpu"])


if __name__ == "__main__":
    main()
