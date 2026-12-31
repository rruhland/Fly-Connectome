"""CL2006. Continue the original rear drive after every triggered preparation."""
from pathlib import Path
import sys

import numpy as np

from . import rival_reserve_trial as trial
from .rival_reserve_trial import ROOT, arm, native, fit, pilot, check

PLAN = ROOT/"FALLBACK.md"
LOCK = "3716e737ccf8155fd104d815afa9f554cedce04338082f4b7eb4801d04084a03"


def path(transfer):
    return ROOT/("continue-transfer.json.gz" if transfer else "continue-development.json.gz")


def run(transfer):
    assert native.pins([PLAN])[str(PLAN)] == LOCK
    files = {PLAN, Path(__file__)}
    location = trial.TRANSFER if transfer else trial.PRACTICE
    original = check.trial.checked(location, files)
    selected = trial.selected(files)
    assert selected == "fast"
    stance, bank = fit.load(files)
    pending = {tuple(r["index"]): r for r in original["rows"] if not r["eligible"]}
    rows = []
    with native.court(files) as court:
        for (_, start, state), p, t, m, _ in trial.cases(transfer, files):
            index = (m["i"], m["p"], m["j"])
            if index not in pending:
                continue
            original = pending.pop(index)
            at = m["start"]
            assert arm.warning(p["obs"][at][1], m["trial"]["guess"])
            old = original["results"]
            stock = pilot.baseline(p, t, m)
            replay = trial.grade(court, state, {"stock": native.fixed(stock)})
            native.equivalent(replay["stock"], old["stock"])
            proposal, _ = trial.precursor(stance, court.limits, np.asarray(p["obs"][at][3][:5]),
                                           p["actions"][at-1], t-at)
            np.testing.assert_array_equal(proposal, old[selected]["pre"])
            changed, reason, q = court.advance(start, state, proposal)
            np.testing.assert_array_equal(q, old[selected]["poses"])
            if reason:
                assert old[selected]["guard"]["reason"] == reason
                result = old[selected]
            else:
                drive = arm.drive(bank, court.limits, original["f"], q[-2], selected)
                actions = dict(continued=pilot.Issue(drive, p["obs"][t:t+46]),
                               fallback=native.fixed(np.array(old[selected]["tape"])))
                graded = trial.grade(court, changed, actions)
                native.equivalent(graded["fallback"], old[selected])
                result = graded["continued"]
                result.update(pre=proposal.tolist(), poses=np.asarray(q).tolist())
            rows.append(dict(index=index, result=result))
            print(index, trial.scores(dict(continued=result), "continued"), result["guard"], flush=True)
        assert not pending
    native.store(path(transfer), files, rows=rows, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    if sys.argv[1] not in ("development", "transfer"):
        raise ValueError(sys.argv)
    run(sys.argv[1] == "transfer")
