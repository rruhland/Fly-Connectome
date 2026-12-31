"""CL2016. Matched-drive stability, full movement checks and follow-up reissue."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys

import numpy as np

from . import rival_cushion_reissue as first, rival_cushion_retest as again
from .rival_cushion_trial import ROOT, metrics, native, score, selected, transfer, CHOICE
from .rival_cushion_reissue import aim, job, check, PRESSURE

PARITY = ROOT/"sustain.json"
OUT = ROOT/"summary.json"


def parity():
    from . import intercept_games as study
    files = {Path(__file__), Path(first.__file__)}
    earlier = json.loads(first.OUT.read_bytes())
    assert native.pins(earlier["pins"]) == earlier["pins"]
    files.update([first.OUT, *map(Path, earlier["pins"])])
    data = metrics.trial.checked(again.OUT, files)
    optical = again.sustain.library(files)
    models = first.live.policy.live.pressure.base.library(files, "settle")
    with np.load(aim.PRACTICE) as npz:
        acquired = models, aim.train(npz), "learned"
    panels = {}

    def direct(optical, limits, prior, name):
        assert name == "rim"
        return again.sustain.Sustained(optical, limits, prior)

    adapter = SimpleNamespace(hold=SimpleNamespace(controller=direct))
    with study.context(), job.guard.supported(), patch.object(check, "live", adapter):
        for panel in ("next", "earlier"):
            source = metrics.trial.checked(ROOT/f"{panel}.json.gz", files)
            table = {tuple(r["index"]): r["result"] for r in data["results"][panel]}
            records = {tuple(r["index"]): dict(count=r["count"], results={"rim": table.pop(tuple(r["index"]))})
                       for r in source["rows"]}
            assert not table
            player = job.player("original", None)
            rows = []
            for i in range(24):
                old = native.read(PRESSURE/f"{panel}-{i}.json.gz")
                actor = again.sustain.Controller(player, acquired, optical)
                assert old["before"] == job.state(player)
                actor.begin((-1, 1)[i % 2])
                rows.append(check.replay(actor, old["game"], i, records))
                assert old["after"] == job.state(player)
            assert not records
            panels[panel] = rows
    with PARITY.open("x") as f:
        json.dump(dict(panels=panels, pins=native.pins(files), cpu=native.cpu()), f, indent=2)
        f.write("\n")


def squared(rows):
    result = []
    for r in rows:
        a, b = (r["results"][k] for k in ("stock", "rim"))
        n = min(r["count"], len(a["q"])-1, len(b["q"])-1)
        costs = [np.sum(np.diff(np.asarray(x["tape"])[:n], n=2, axis=0)**2) for x in (a, b)]
        result.append(dict(index=r["index"], increase=float(costs[1]-costs[0])))
    return result


def summarize(panel, source, extra, files):
    rows = source["rows"]
    table = {tuple(r["index"]): r["result"] for r in extra}
    differences = []
    for r in rows:
        a = r["results"]
        if "rim" not in r["first"]:
            a["sustain"] = a["stock"]
            continue
        r["first"]["sustain"] = r["first"]["rim"]
        a["sustain"] = table.pop(tuple(r["index"]))
        if a["soft"] != a["sustain"]:
            differences.append(r["index"])
    assert not table
    prior = score.check(panel, source, files)
    roles = ["stock", "rim", *source["roles"], "sustain"]
    return dict(prior=prior, screened=len(rows)+len(source["skipped"]), graded=len(rows),
                bypassed=len(source["skipped"]), bypass_awards=sum(r["native"][1] for r in source["skipped"]),
                recorded=sum(r["native"][1] for r in rows), revised=differences,
                totals={k: score.stats(rows, k) for k in roles}, squared=squared(rows),
                drive=score.paired(rows, ("stock", "rim", "soft", "sustain")),
                approach=metrics.motion(rows, ("stock", "rim", "soft", "sustain")))


def analyze():
    files = {Path(__file__)}
    report = dict(role=selected(files))
    cpu = json.loads(CHOICE.read_bytes())["cpu"]
    for path in (first.OUT, PARITY):
        proof = json.loads(path.read_bytes())
        assert native.pins(proof["pins"]) == proof["pins"]
        files.update([path, *map(Path, proof["pins"])])
        cpu += proof["cpu"]
    retest = metrics.trial.checked(again.OUT, files)
    checks = retest["checks"]
    cpu += retest["cpu"]
    for panel in ("development", *transfer.PANELS):
        data = metrics.trial.checked(ROOT/f"{panel}.json.gz", files)
        report[panel] = summarize(panel, data, retest["results"][panel], files)
        checks += data["checks"]
        cpu += data["cpu"]
    report.update(checks=checks, pins=native.pins(files), cpu=cpu+native.cpu())
    return report


if __name__ == "__main__":
    sys.setrecursionlimit(7900)
    if sys.argv[1:] == ["parity"]:
        parity()
    elif not sys.argv[1:]:
        report = analyze()
        with OUT.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        print(report["role"], report["checks"], report["cpu"])
    else:
        raise ValueError(sys.argv)
