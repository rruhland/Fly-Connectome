"""CL1866 follow-up. Passive agreement at the first apparent descent."""
from dataclasses import replace
import gzip
import json
from math import sqrt
from pathlib import Path
from time import process_time

import numpy as np

from . import wrist_descent_score as primary
from .wrist_descent_score import BASE, ROOT, POS, NEG, TRANSFER, eye

PLAN = ROOT/"EARLY.md"
LOCK = "7fc86c9159e97344a95f404de4e40ce36a46ac797bdb3d7dbf0c4308ee687000"
PRIOR = ROOT/"results.json.gz"
TOLERANCE = .016
MODELS = ("early", "local", "scrambled", "frozen", "vertical")
CHECKS = ("early", "horizontal", "pair", "support", "history", "local_history")
SCENES = ("slower", "contrast", "common", "independent")


def records(files):
    yield from primary.load(files)
    scenes = primary.read(BASE/"cl872_local_contrast/panel.json.gz", files)["fresh"]
    assert len(scenes) == 120
    for i in range(0, 120, 15):
        rows = scenes[i:i+15]
        assert tuple(r["kind"] for r in rows) == POS+NEG+("swap0",)
        assert rows[0]["frames"] == rows[-1]["frames"]
        for r in rows[:-1]:
            yield "contrast", r["seed"], r["kind"], r["frames"], r["deadline"]
    stationary = primary.read(BASE/"cl990_descent_shape/frames.json.gz", files)
    assert len(stationary) == 64
    for r in stationary:
        assert r["acquisition"] in (98924, r["seed"])
        name = "common" if r["acquisition"] == 98924 else "independent"
        yield name, r["seed"], r["kind"], r["frames"], r["deadline"]


def first(frames):
    previous = []
    for d in frames:
        g, w = d["gate"], d.get("wrist")
        if g["evidence"]:
            ctx, cause = eye.prepare(previous, g["read"], g["stamp"], d["ball"], w["stamp"] if w else None)
            return ctx, eye.mark(w["ball"]) if w else None, g["read"], cause
        previous.append(eye.available(d))
    return None, None, None, "no_evidence"


def onset(t, d):
    return t-sqrt(2*d/eye.GRAVITY)


def clock(ctx, wrist):
    side = eye.relative(ctx.side, ctx.side_rest)
    down = side[1] > 0 and wrist[1] > 0
    prior = None
    if ctx.prior:
        t, p = ctx.prior[-1]
        distance = eye.relative(p, ctx.wrist_rest)[1]
        if distance >= .14:
            prior = onset(t, distance)
    offset = span = None
    if down:
        stamps = [onset(ctx.side_at, side[1]), onset(ctx.wrist_at, wrist[1])]
        offset = stamps[1]-stamps[0]
        if prior is not None:
            span = max(*stamps, prior)-min(*stamps, prior)
    return dict(offset=offset, span=span, preceding=prior is not None)


def agreement(ctx, wrist, error, local):
    timing = clock(ctx, wrist)
    base = error <= eye.RADIUS
    centered = abs(eye.relative(ctx.side, ctx.side_rest)[0]) <= eye.RADIUS
    paired = timing["offset"] is not None and abs(timing["offset"]) <= TOLERANCE
    complete = timing["span"] is not None and timing["span"] <= TOLERANCE
    ok = dict(early=base, horizontal=base and centered, pair=base and centered and paired,
              support=None, history=None, local_history=None)
    if timing["preceding"]:
        ok.update(support=ok["pair"], history=base and centered and complete,
                  local_history=local <= eye.RADIUS and centered and complete)
    return {k: None if v is None else bool(v) for k, v in ok.items()}, timing


def errors(ctx, target, weights):
    local = eye.predict(ctx)
    values = {k: eye.predict(ctx, m) for k, m in weights.items()}
    values.update(local=local, vertical=[0., local[1]])
    return {k: eye.mismatch(v, target) for k, v in values.items()}


def stress(ctx, target, weights):
    results = {}
    for source in primary.SOURCES:
        out = results[source] = {}
        for name, direction in primary.DIRECTIONS.items():
            u, v, r = ctx.side
            delta = np.asarray(direction)*ctx.side_rest[2] if source != "wrist" else np.zeros(2)
            candidate = replace(ctx, side=(u+delta[0], v+delta[1], r))
            other = target+np.asarray(direction) if source != "side" else target
            if candidate.side[1] <= candidate.side_rest[1]:
                # Outside the stated downward model even before checking the other camera.
                out[name] = {k: False for k in CHECKS}
            else:
                err = errors(candidate, other, weights)
                out[name] = agreement(candidate, other, err["early"], err["local"])[0]
    return results


def evaluate(row, sample, weights):
    panel, seed, kind, _, deadline = row
    ctx, mark, read, cause = sample
    item = dict(seed=seed, kind=kind, panel=panel, read=read, status=cause, results={},
                lead_ms=(deadline-read)*1000 if deadline is not None and read is not None else None,
                checks=dict.fromkeys(CHECKS))
    if ctx is None or mark is None:
        if ctx is not None:
            item["status"] = "no_target"
        return item
    wrist = eye.relative(mark, ctx.wrist_rest)
    err = errors(ctx, wrist, weights)
    ok, timing = agreement(ctx, wrist, err["early"], err["local"])
    item.update(checks=ok, timing=timing, results=err, wrist=wrist, side=eye.relative(ctx.side, ctx.side_rest))
    if panel in TRANSFER:
        item["stress"] = stress(ctx, wrist, weights)
    return item


def report(rows):
    checks = {}
    for method in CHECKS:
        matches = [r for r in rows if r["checks"][method]]
        lead = [r["lead_ms"] for r in matches if r["lead_ms"] is not None]
        checks[method] = dict(n=sum(r["checks"][method] is not None for r in rows),
                              within=len(matches), timely=sum(t > 0 for t in lead),
                              whole=sum(t >= 1000./30-1.e-9 for t in lead))
    return dict(n=len(rows), opportunities=sum(r["read"] is not None for r in rows), checks=checks,
                counts={s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
                results={m: primary.errors([r["results"][m] for r in rows if r["results"]]) for m in MODELS})


def paired(rows):
    drops = {r["seed"]: r for r in rows if r["kind"] == "drop"}
    table = {}
    for kind in NEG:
        negative = [r for r in rows if r["kind"] == kind]
        if not negative:
            continue
        assert len(negative) == len(drops) == len({r["seed"] for r in negative})
        table[kind] = {}
        for k in CHECKS:
            pairs = [(drops[r["seed"]]["checks"][k], r["checks"][k]) for r in negative]
            ok = [(a, b) for a, b in pairs if a is not None and b is not None]
            table[kind][k] = dict(n=len(ok), silent=len(pairs)-len(ok),
                                  separated=ok.count((True, False)), both=ok.count((True, True)))
    return table


def displacement(rows):
    stats = {}
    for k in CHECKS:
        selected = [r for r in rows if r["checks"][k]]
        stats[k] = {}
        for s in primary.SOURCES:
            vals = [d[k] for r in selected for d in r["stress"][s].values()]
            stats[k][s] = dict(n=len(vals), detected=vals.count(False), silent=vals.count(None))
    return stats


def total(rows, known):
    test = [r for r in rows if r["panel"] in TRANSFER]
    critical = [r for r in test if r["seed"] in known]
    assert len(test) == 48 and len(critical) == 5
    panels = {k: report([r for r in rows if r["panel"] == k]) for k in (*TRANSFER, "practice", "hold")}
    comparisons = {}
    for name in SCENES:
        sub = [r for r in rows if r["panel"] == name]
        comparisons[name] = dict(positive=report([r for r in sub if r["kind"] in POS]),
                                 negative=report([r for r in sub if r["kind"] in NEG]),
                                 paired=paired(sub))
    all_neg = report([r for r in rows if r["panel"] in SCENES and r["kind"] in NEG])
    stress = displacement(test)
    all_tests, five = report(test), report(critical)
    better = {k: all(panels[k]["results"]["early"]["mean"] < panels[k]["results"][m]["mean"]
                     for m in ("local", "scrambled", "frozen")) for k in TRANSFER}
    coverage = {k: five["checks"][k]["whole"] >= 4 and all_tests["checks"][k]["within"] >= .8*48
                for k in CHECKS}
    success = {k: coverage[k] and all_neg["checks"][k]["within"] == 0 and
               all(v["n"] and v["detected"] >= .9*v["n"] for v in stress[k].values()) for k in CHECKS}
    return dict(panels=panels, critical=five, transfer=all_tests, challenge=comparisons, negative=all_neg,
                better=better, coverage=coverage, identity=success, displacement=stress)


def run():
    started = process_time()
    assert primary.digest(PLAN) == LOCK
    files = {PLAN, Path(__file__)}
    prior = primary.read(PRIOR, files)
    for p, h in prior["pins"].items():
        assert primary.digest(Path(p)) == h
        files.add(Path(p))
    cases = list(records(files))
    assert len(cases) == 392
    samples = [first(c[3]) for c in cases]
    verified = {r["seed"] for r in prior["rows"] if r["panel"] == "practice" and r["verified"]}
    known = {r["seed"] for r in prior["rows"] if r["panel"] == "recent" and not r["verified"]}
    practice = [(s[0], s[1]) for r, s in zip(cases, samples, strict=True)
                if r[0] == "practice" and r[1] in verified and s[0] and s[1]]
    weights = dict(early=eye.fit(practice), scrambled=eye.fit(practice, scramble=True),
                   frozen=np.array(prior["weights"]["prior"]))
    rows = [evaluate(c, s, weights) for c, s in zip(cases, samples, strict=True)]
    scores = total(rows, known)
    pins = {str(p.resolve().relative_to(Path.cwd())): primary.digest(p) for p in files}
    return dict(pins=pins, support=len(practice), rows=rows, summary=scores,
                weights=weights, cpu=process_time()-started)


def main():
    data = run()
    payload = json.dumps(data, default=lambda x: x.tolist(), sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT/"early.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    print("Lessons", data["support"], "earlier", data["summary"]["coverage"],
          "identity", data["summary"]["identity"], "CPU", data["cpu"])


if __name__ == "__main__":
    main()
