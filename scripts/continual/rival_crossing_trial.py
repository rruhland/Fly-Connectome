"""CL2025. Reissue common posture and previous variants from identical recoveries."""
from pathlib import Path
import sys

import numpy as np

from . import rival_crossing as player, rival_reserve_trial as trial, rally_reuse_screen as source
from .rival_reserve_trial import pilot, native, fit, arm, check

ROOT = Path("artifacts/cl2025_rival_crossing")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "588e7fcdc95f6efae439af144857f4ca5adcddb2e86662b4a3ff5aa68c0a4cea"
ROLES = ("stock", "fast", "shared", "direct")


def compare(court, models, old, direct, start, state, p, t, m):
    results = trial.process(court, models, start, state, p, t, m, ("fast",))
    native.equivalent(results["stock"], old["stock"])
    results["shared"] = results.pop("fast")
    earlier = old["fast"]
    prior, reason, q = court.advance(start, state, np.array(earlier["pre"]))
    assert not reason
    np.testing.assert_array_equal(q, earlier["poses"])
    plain = trial.grade(court, prior, {"fast": native.fixed(np.asarray(earlier["tape"]))})
    native.equivalent(plain["fast"], earlier)
    results["fast"] = earlier
    b = m["trial"]
    branch = b.get("branch", "wait")
    f = m["r"]["choice"]["f"]
    record = results["shared"]
    results["direct"] = record
    if (arm.late.enabled(f, branch) or not player.ordinary.eligible(branch, b.get("trigger"))
            or "q" not in record):
        return results
    changed, reason, q = court.advance(start, state, np.asarray(record["pre"]))
    assert not reason
    np.testing.assert_array_equal(q, record["poses"])
    np.testing.assert_array_equal(direct.home, p["obs"][0][3][:5])
    revision = m["r"]["revision"]
    driver = player.ordinary.Return(direct, f, np.array(changed["ref"]), court.limits, branch,
                                    "travel", revision["gain"], revision["length"])

    def issue(k, measured, ref):
        if k >= 46:
            return np.zeros(5)
        assert driver.k == k
        return driver.issue(p["obs"][t+k][1] if k in (0, 4) else None)

    result = trial.grade(court, changed, {"direct": issue})["direct"]
    result.update(pre=record["pre"], poses=record["poses"])
    results["direct"] = result
    return results


def run(panel):
    assert __debug__ and native.pins([PLAN])[str(PLAN)] == LOCK
    assert panel in ("development", "transfer")
    transfer = panel == "transfer"
    path = ROOT/f"{panel}.json.gz"
    assert not path.exists()
    ordinary = player.ordinary
    files = pilot.sources() | {Path(__file__), PLAN, source.PRACTICE, *source.TRAIN,
                               Path(ordinary.motor.ramp.__code__.co_filename)}
    modules = (player, trial, arm, fit, check, check.trial, source, ordinary, ordinary.motor,
               ordinary.revision, ordinary.revision.cam, ordinary.revision.flight)
    files.update(Path(mod.__file__) for mod in modules)
    if transfer:
        check.trial.checked(ROOT/"development.json.gz", files)
    _, high = fit.load(files)
    regular = source.bank()
    stance, info = player.acquire(source.read(source.PRACTICE)["games"], regular, high)
    print(info, flush=True)
    models = stance, pilot.weights.load(files)[1][1], high
    direct = player.Direct(regular, info["home"])
    old = check.trial.checked(trial.TRANSFER if transfer else trial.PRACTICE, files)
    pending = {tuple(r["index"]): r for r in old["rows"]}
    rows, bypass = [], []
    with native.court(files) as court:
        for (_, start, state), p, t, m, _ in trial.cases(transfer, files):
            if not m["j"]:
                continue
            index = [m["i"], m["p"], m["j"]]
            packet = p["obs"][m["start"]][1]
            b = m["trial"]
            branch = b.get("branch", "wait")
            f = m["r"]["choice"]["f"]
            row = dict(index=index, packet=packet, hint=b["guess"], f=f, branch=branch,
                       eligible=arm.late.enabled(f, branch), original=pilot.legal(p, m))
            if not arm.warning(packet, b["guess"]):
                bypass.append(row)
                continue
            history = pending.pop(tuple(index))
            assert history["f"] == f and history["packet"] == packet
            row["results"] = compare(court, models, history["results"], direct, start, state, p, t, m)
            rows.append(row)
            print(index, branch, row["eligible"], [trial.scores(row["results"], k) for k in ROLES],
                  native.cpu(), flush=True)
        assert not pending and len(bypass) == len(old["bypass"])
        native.store(path, files, rows=rows, bypass=bypass, info=info, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    run(sys.argv[1])
