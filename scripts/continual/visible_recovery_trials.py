"""CL433 native branches with matched recovery choices on CL290 A and B."""
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

ROOT = Path("artifacts/cl433_visible_recovery")


def median_reference(bank, launch):
    """Exclude the entire current launch, including prior wins on the same point."""
    return np.median([v["goal"][:5] for v in bank if "goal" in v and v["source"] != launch], axis=0)


def run(panel):
    sys.setrecursionlimit(5000)
    core = sorted(os.sched_getaffinity(0))[panel]
    os.sched_setaffinity(0, {core})
    start = process_time()
    from . import prepare_trials as trial
    from .prepare_trials import (setup, learner, cap, cue, job, access, stand, motor,
                                 early, digest, _read, _write)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt29_rally_physics as phy, tt1065_rotary_transfer as kine

    path = trial.ROOT / f"panel-{panel}.json"
    prior = _read(path)
    assert all(digest(k) == v for k, v in prior["pins"].items())
    files = {Path(__file__), ROOT / "PROTOCOL.md", path, Path(trial.__file__)}
    files.update(map(Path, prior["pins"]))
    known = {tuple(v["index"]): v for v in prior["rows"]}
    arm = kine.Arm()
    arm.coef[:3, 0] += stand.DELTA
    player = motor.Motor(False)
    inputs = list(cue.arrivals(files))
    bank = trial.examples(arm, files, inputs)
    a, body, sim, scene, guard = access.setup(t, core, np.zeros(3))
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
        for r, p, before, normal in trial.states(panel, files, inputs):
            ix = r["game"], r["point"], r["leg"]
            ref = known.pop(ix)
            launch = r["launch"]
            assert launch == ref["launch"]
            fold = [v for v in bank if v["source"] != launch]
            pick = learner.choose(fold, np.asarray(r["packets"][0][1]))
            assert (pick["source"], pick["leg"]) == (ref["source"], ref["demo"])
            center = median_reference(bank, launch)
            tick, receipt = early.record.schedule(p, r["leg"])
            assert tick == before["tick"] < receipt <= r["first"] <= r["normal"]
            actions = np.asarray(p["actions"][tick:r["normal"]])
            error = early.check(a, body, long, phy, before, normal, actions)
            lead = r["onset"] - r["normal"]
            x = cap.index(p, r["leg"])[1]["x"]

            def grade(state, u=None):
                if u is None:
                    u = player.choose(x, state["q"], state["ref"])[0][:lead+32]
                assert u.shape == (lead+32, 5) and abs(u).max() <= .8
                result = job.branch(t, long, a, sim, body, state, lead, u[None])
                return trial.prior.result(result, 0)

            original = grade(normal)
            assert original == ref["wait"] and original["award"][0] == r["legal"]
            changed, u, reason = trial.prepare(a, body, long, guard, phy, player,
                                               r, p, before, normal, pick)
            assert not reason
            keep = grade(changed, u)
            assert keep == ref["ready"]
            outcomes = dict(original=original, keep=keep)
            for role, when in (("early", receipt), ("late", r["first"])):
                # Common preparation until the public trigger, then a fixed reference.
                state, reason = setup.change(a, body, long, guard, phy, before,
                                             dict(normal, ref=center), actions, when-tick, True)
                if reason:
                    outcomes[role] = dict(invalid=reason, award=[False]*3, hit=False)
                else:
                    outcomes[role] = grade(state)
            rows.append(dict(index=ix, launch=launch, low=r["low"], error=error,
                             lead=r["normal"]-receipt, extra=r["first"]-receipt,
                             outcomes=outcomes))
            if len(rows) % 10 == 0:
                print(panel, len(rows), flush=True)
    a.close()
    scene.close()
    assert not known
    pins = {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}
    _write(ROOT / f"panel-{panel}.json", dict(rows=rows, pins=pins, cpu=process_time()-start))


if __name__ == "__main__":
    run(int(sys.argv[1]))
