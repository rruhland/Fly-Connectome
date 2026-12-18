"""CL450. Audit late information, previous wins exposed and every issued command."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import deep_trigger as trial, branch_posture_score as prior
from .deep_trigger import ROOT, ROLES, teacher


def audit(item, info, source, limits):
    r, p, start = source
    assert item["key"] == list(info["key"])
    assert item["first"] == r["first"] == info["first"]
    assert item["receipt"] == info["receipt"]
    assert item["bits"] == info["labels"]
    assert item["vote"] == info["vote"] and item["start"] == start
    assert item["signal"] == (list(info["signal"]) if info["signal"] else None)
    at = round(r["cue"]+r["fits"]["free"]["clock"])
    assert item["at"] == at and item["bits"] == teacher.code(r["reference"][at-5])
    receipt = item["receipt"]
    crossing = receipt+item["signal"][0] if item["signal"] else None
    trials = item["trials"]
    result = {}
    for role in ROLES:
        record = trials[role]
        pre, post = trial.choices(role, item["bits"], item["vote"], r["target"], item["signal"])
        for run in [record["nominal"], *record["shifts"]]:
            ref = np.array(p["obs"][start][3])
            for t, command in enumerate(run["actions"], start):
                target = pre if crossing is None or t < crossing else post
                expect, ref = teacher.action(t, receipt, r["first"], r["target"], target,
                                             r["reference"], at, ref, limits)
                assert command == expect.tolist()
            assert not run["hit"] or run["hit"]["step"] > at-6
        result[role] = prior.grade(record)
    for role in ("late", "public"):
        n = (crossing if crossing is not None else item["first"])-start
        baseline = trials["fold"]["nominal"]["actions"]
        assert baseline[:n] == trials[role]["nominal"]["actions"][:n]
        if crossing is None:
            assert trials["fold"] == trials[role]
    early = None if crossing is None else item["rival"]-crossing
    return dict(key=item["key"], prior=item["prior"], bits=item["bits"], vote=item["vote"],
                public=trial.late_bits(item["signal"][1]) if crossing is not None else None,
                lead=early, signal=item["signal"], actions=result)


def report():
    sys.setrecursionlimit(6000)
    from . import shared_preparation as study
    start = process_time()
    files = {Path(__file__), ROOT/"PROTOCOL.md", Path(prior.__file__), Path(trial.__file__),
             Path(teacher.__file__), Path(study.__file__), study.old.study.game.motor.BANK}
    limits = study.old.study.game.motor.Motor(False).limits[:, :5]
    history = trial.prepare(files, study)
    sources = {(r["player"], r["launch"], r["leg"]): (r, p, t)
               for r, p, t in study.cases(files)}
    base = study.paths.load(files, teacher.ROOT/"results.json")
    controls = {tuple(r["key"]): r for r in base["rows"]}
    assert base["passed"] and prior.report() == base
    rows = []
    cpu = 0.
    native = 0
    for slot in range(2):
        data = study.paths.load(files, ROOT/f"part-{slot}.json.gz")
        cpu += data["cpu"]
        for item in data["rows"]:
            key = tuple(item["key"])
            out = audit(item, history[key], sources.pop(key), limits)
            ref = controls.pop(key)
            assert ref["prior"] == out["prior"] and ref["bits"] == out["bits"]
            native += sum(v["count"] for k, v in out["actions"].items()
                          if out["signal"] or k in ("fold", "idle"))
            out["actions"].update({k:ref["actions"][k] for k in ("common", "three", "original")})
            rows.append(out)
    assert not sources and not controls and len(rows) == 12
    ordinary = [v for v in history.values() if not v["low"]]
    exposed = [v["key"] for v in ordinary if v["signal"]]
    assert len(ordinary) == 70
    stats = {role: prior.summary(rows, role) for role in (*ROLES, "common", "three", "original")}
    passed = len(exposed) <= 7 and all(
        len(stats[k]["stable_launches"]) >= 3 and stats[k]["prior"]["legal"] >= 5
        and not stats[k]["all"]["clearance"] for k in ("late", "public"))
    pins = {str(f.resolve().relative_to(Path.cwd())): prior.digest(f) for f in files}
    return dict(rows=rows, stats=stats, passed=passed, exposed=exposed,
                ordinary_launches=len({v["key"][1] for v in ordinary}),
                exposed_launches=len({v[1] for v in exposed}), native=native,
                cpu=cpu, audit_cpu=process_time()-start, pins=pins)


if __name__ == "__main__":
    import json
    d = report()
    (ROOT/"results.json").write_text(json.dumps(d, separators=(",", ":"), allow_nan=False)+"\n")
    print(d["passed"], d["cpu"], d["audit_cpu"], d["native"], len(d["exposed"]))
    for k, v in d["stats"].items():
        print(k, v)
