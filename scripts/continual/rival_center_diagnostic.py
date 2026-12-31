"""CL2004. Score frozen commands only. No feedback from this file to the actor."""
from pathlib import Path
import sys

import numpy as np

from . import rival_center_trial as trial
from .rival_center_trial import ROOT, native, pilot

PLAN = ROOT/"DIAGNOSTIC.md"
LOCK = "38398142ecac2f5a9bb0f17d9c33e2146ac5876430d1dcfde2065c10d543e635"
OUT = ROOT/"diagnostic.json.gz"


def inspect(court, state, record):
    rates = np.zeros((1, court.replay.model.HORIZON, 5))
    rates[0, :46] = record["tape"]
    cut = court.body.restore(state, court.native, court.hand, court.long)
    output = []
    for mm, expected in zip((0., -1., 1.), record["grades"], strict=True):
        changed = court.t.A.shifted(court.native, cut, mm/1000.)
        result, _, _ = court.replay.proof(court.job, court.env, changed, rates)
        got = dict(hit=bool(result["approach"][0, 18]), win=bool(result["legal"][0]),
                   approach=native.finite(result["approach"][0]))
        for name in ("hit", "win", "approach") if not mm else ("hit", "win"):
            assert got[name] == expected[name]
        output.append(got)
    return output


def through_contact(court, state, record):
    # The physics clock accumulates floating error over a long game.
    # Round to integer physics steps before converting to controller reads.
    g = record["grades"][0]
    count = min(len(record["q"]), 46)
    if g["hit"]:
        steps = round(480.*g["approach"][0])
        count = min(count, (steps+7)//8)
    assert count > 0
    _, reason, q = court.advance(state, state, np.asarray(record["tape"])[:count])
    if not reason:
        np.testing.assert_allclose(q[:count], record["q"][:count], rtol=0., atol=1.e-7)
    return dict(count=count, reason=reason)


def run():
    assert not OUT.exists() and native.pins([PLAN])[str(PLAN)] == LOCK
    files = {Path(__file__), PLAN}
    pilot_rows = trial.checked(pilot.TRIAL, files)["rows"]
    earlier = {tuple(r["index"]): r for r in pilot_rows if len(r["results"]) > 1}
    current = {tuple(r["index"]): r for r in trial.checked(trial.DEV, files)["rows"]}
    rows = []
    with native.court(files) as court:
        for state, _, _, m in trial.cases("settle", files):
            index = (m["i"], m["p"], m["j"])
            if index not in current:
                continue
            grades = inspect(court, state, current.pop(index)["results"]["optical"])
            guards = {k: through_contact(court, state, row)
                      for k, row in earlier.pop(index)["results"].items() if k != "stock"}
            rows.append(dict(index=index, grades=grades, guards=guards))
            print(index, np.round([g["approach"][3]-g["approach"][6] for g in grades], 4),
                  [g["reason"] for g in guards.values() if g["reason"]], flush=True)
    assert len(rows) == 7 and not earlier and not current
    native.store(OUT, files, rows=rows, checks=3*len(rows))


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    run()
