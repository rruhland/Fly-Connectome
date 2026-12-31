"""CL2044. Reissue all memory reads and isolate forecast quality on common histories."""
import json
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import surface_return44_play as study, response_rate39_report as report
from .surface_return44_play import ROOT, delivery, N, T, learner

SEGMENTS = dict(all=range(12), first=[0], early=[1,2,3], changed=[4], next=[5,6,7],
                restored_first=[8], restored=[9,10,11], after=[1,2,3,5,6,7,9,10,11])


def forecasts(rows):
    actors = study.actors()
    out = []
    for y in rows:
        r = y["reading"]
        if r is not None and r["arcs"][0][2] > 0.:
            u, v = r["arcs"][0][:2]
            # Optical input for the diagnostic belongs to the ordinary actor.
            out.append(dict(i=y["i"], j=y["j"], errors={k: abs(float(a.estimate().ratio(u))-v-.003)
                                                       for k,a in actors.items()}))
        for a in actors.values():
            a.observe(r)
    return out


def read(body, files):
    total, examples, checks = 0., 0, []
    rows = {k: [] for k in learner.MODES}
    for i in range(N):
        path = ROOT / f"{body}-{i}.json.gz"
        d = delivery.read(path)
        files.update([path, *map(Path, d["pins"])])
        assert d["body"] == body and d["i"] == i and tuple(d["names"]) == study.names(i)
        total += d["cpu"]
        examples += len(d["data"])
        players = study.actors()
        for key,a in players.items():
            assert len(d["histories"][key]) == T
            for j,x in enumerate(d["histories"][key]):
                assert x["before"] == a.summary()
                y = d["data"][x["row"]]
                a.observe(y["reading"])
                assert x["after"] == a.summary()
                if j == 0:
                    assert x["row"] == 0
                rows[key].append(dict(y, i=i, j=j, applied=None,
                                 before=x["before"], after=x["after"]))
        checks.extend(forecasts(rows["ordinary"][-T:]))
    return rows, checks, total, examples


def evaluate(body, files):
    rows, checks, total, examples = read(body, files)
    phases = {}
    for name, group in SEGMENTS.items():
        subset = {k:[r for r in v if r["j"] in group] for k,v in rows.items()}
        comparisons = {k:report.contrast(subset["recall"], a) for k,a in subset.items() if k!="recall"}
        grade = {k:report.base.grade(a, True) for k,a in subset.items()}
        sampled = [x for x in checks if x["j"] in group]
        errors = {k:float(np.mean([x["errors"][k] for x in sampled])) for k in rows} if sampled else {}
        phases[name] = dict(grade=grade, vs=comparisons, readings=len(sampled), ratio_error=errors)
    m = phases["all"]
    g, c = m["grade"], m["vs"]
    tests = {}
    for ref in ("ordinary","frozen"):
        a,b = g["recall"],g[ref]
        tests[ref] = dict(net=c[ref]["combined"]["omitted"]>0,
                openings=a["combined"][1]>=b["combined"][1],
                triples=a["combined"][3]>=b["combined"][3],
                strict=a["combined50"][2]>=b["combined50"][2],
                turns=a["measured"][3]<=1.05*b["measured"][3],
                jerk=a["measured"][2]<=1.05*b["measured"][2])
    passed = all(all(x.values()) for x in tests.values())
    errors = m["ratio_error"]
    again = bool(any(g["recall"]["combined"][j] > g["ordinary"]["combined"][j] for j in (2,3))
                 or errors["recall"] <= .90*errors["ordinary"])
    recurring = phases["restored"]["vs"]["forget"]["combined"]["omitted"] > 0
    print(body, {k:v["combined"] for k,v in g.items()},errors,passed,again,recurring)
    return dict(phases=phases, unique=examples, play=total, checks=tests, passes=passed,
                repeat=again, recurrence=recurring)


def main():
    start = process_time()
    files = {Path(__file__), *[Path(m.__file__) for m in (report, report.base, report.timing)]}
    one = evaluate("test", files)
    two = evaluate("desk", files) if one["repeat"] and "finish" in sys.argv else None
    t = process_time()-start
    path = ROOT / ("summary.json" if two or not one["repeat"] else "decision.json")
    if two:
        prior = ROOT / "decision.json"
        files.add(prior)
        d = json.loads(prior.read_bytes())
        assert one == d["test"] and delivery.pins(map(Path,d["pins"])) == d["pins"]
        t += d["scoring"]
    with path.open("x") as f:
        json.dump(dict(test=one, desk=two, scoring=t, pins=delivery.pins(files),
                       cpu=t + one["play"] + (two["play"] if two else 0.)), f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
