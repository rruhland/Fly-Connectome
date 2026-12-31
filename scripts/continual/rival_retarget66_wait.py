"""CL2066 exploratory wait comparison, selected after the first development panel."""
from pathlib import Path
import sys

import numpy as np

from . import rival_retarget66_trial as trial
from . import rival_retarget66_score as grade
from .rival_retarget66_trial import checked, archive, shadow, study, player, ROOT

PLAN = ROOT/"WAITS.md"
MOTION = ROOT/"waits.json.gz"
SUMMARY = ROOT/"waits.json"
OPTIONS = ("carry", "frozen", "cold", "raw")


def compare(match, court, case, sample, row, memory):
    (_, _, state), p, t, meta, _ = case
    assert sample["branch"] == row["branch"] == "wait"
    assert row["index"] == sample["index"] == [meta["i"], meta["p"], meta["j"]]
    memory.home = np.array(p["obs"][0][3][:5])
    f = np.array(sample["fixed"])
    tapes, _ = trial.rates(memory, court.limits, p, t, meta, sample)
    actions = {}
    for k in OPTIONS:
        g = sample["estimates"][k]
        actions[k], _ = player.revise(memory.keys, memory.home, court.limits, tapes["fixed"],
                                      f, None if g is None else np.array(g), full=True)
        np.testing.assert_array_equal(actions[k][:4], tapes["fixed"][:4])
    np.testing.assert_array_equal(actions["carry"], tapes["full"])
    out = court.run(state, {k:match.env.fixed(u) for k,u in actions.items()})
    verified = out["carry"]
    previous = grade.movement(row, "full")
    assert previous["grades"] == verified["grades"]
    np.testing.assert_array_equal(previous["tape"], verified["tape"])
    np.testing.assert_array_equal(previous["q"], verified["q"])
    shadow.measure(court, state, {"carry":verified}, row["horizon"])
    return dict(index=sample["index"], results=out)


def run():
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(8000)
    files = {PLAN, Path(__file__)}
    checked(grade.SUMMARY, files)
    record = checked(study.EVIDENCE, files)
    memory = archive.Ordinary()
    audit = {}
    with match.native(files) as court:
        for panel, folder in study.SOURCE.items():
            audit[panel] = []
            data = checked(trial.path(panel), files)
            rows = {tuple(r["index"]):(s,r) for s,r in zip(record["panels"][panel], data["rows"],
                    strict=True) if r["branch"] == "wait"}
            for case in archive.cases(match, folder, panel, files):
                m = case[3]
                idx = (m["i"],m["p"],m["j"])
                if idx in rows:
                    audit[panel].append(compare(match, court, case, *rows.pop(idx), memory))
            assert not rows
            print(panel, len(audit[panel]), court.checks, round(match.env.cpu(),1), flush=True)
        match.store(MOTION, files, audit=audit, checks=court.checks)


def qualify(rows, metrics):
    keep = ("fixed", "archive", *OPTIONS)
    report = grade.describe(rows, metrics)
    # Remove controls with a different revision rule on waits.
    report["roles"] = {k:report["roles"][k] for k in keep}
    report["controls"] = {k:report["controls"][k] for k in OPTIONS[1:]}
    return report


def score():
    from time import process_time
    from . import rival_center_score as metrics
    from .rival_clock38_history import save
    files = {PLAN, Path(__file__)}
    base = checked(grade.SUMMARY, files)
    audit = checked(MOTION, files)
    assert audit["checks"] == 73*len(OPTIONS)*3
    all_rows, panels = [], {}
    for p in study.SOURCE:
        extras = iter(audit["audit"][p])
        rows = checked(trial.path(p), files)["rows"]
        for row in rows:
            row["panel"] = p
            if row["branch"] == "wait":
                extra = next(extras)
                assert row["index"] == extra["index"]
                for role in OPTIONS:
                    key = "wait_"+role
                    row["roles"][role] = key
                    row["results"][key] = extra["results"][role]
        assert next(extras, None) is None
        panels[p] = qualify(rows, metrics)
        all_rows.extend(rows)
    total = qualify(all_rows, metrics)
    result = grade.gate(total, panels, base["decision"]["checks"]["forecast"])
    times = dict(native=audit["cpu"], scoring=process_time())
    save(SUMMARY, dict(total=total, panels=panels, decision=result, cpu=times, pins=study.pins(files)))
    print(result, times)
    print({k:(v["total"],v["saved"],v["displaced"]) for k,v in total["roles"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "native":
        run()
    elif sys.argv[1] == "score":
        score()
    else:
        raise ValueError(sys.argv[1])
