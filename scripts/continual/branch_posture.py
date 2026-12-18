"""CL443. Isolate how many preparation choices an assisted low stroke needs."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl443_branch_posture")
ROLES = ("original", "common", "three", "one", "wrong")


def code(goal):
    """Diagnostic teacher only. The target itself is unavailable at receipt."""
    return [bool(goal[0] > 0), bool(goal[2] > 0), bool(goal[4] > -.75)]


def posture(bits, role, common):
    if role == "common":
        return common
    right, extended, roll = bits
    if role == "wrong":
        extended = not extended
    sign = 1 if right else -1
    if extended:
        goal = np.array([1.5*sign, -1.45, 1., .65, .75 if roll else -2.25])
    else:
        goal = np.array([.75*sign, -1.70, -1.65, 1.10, -.10 if roll else -1.40])
    if role == "one":
        goal[[0, 4]] = common[[0, 4]]
    return goal


def action(t, receipt, first, common, goal, path, at, ref, limits):
    if t < receipt:
        target = common
    elif t < first:
        target = goal
    else:
        target = path[min(len(path)-1, max(at-5, t+1))]
    stride, lo, hi = limits
    cmd = np.clip((target-ref)/stride, -.8, .8)
    return np.r_[cmd, 0.], np.clip(ref+stride*cmd, lo, hi)


def case(a, guard, w, limits, old, checkpoint, r, p, start, archived):
    j = r["leg"]
    at = round(r["fits"]["free"]["clock"] + r["cue"])
    first = r["first"]
    receipt = next(i for i in range(start, first+1) if p["obs"][i][0])
    assert start < receipt < first < at-6
    path = r["reference"]
    bits = code(path[at-5])
    a.launch(p["shot"], card=p["card"])
    a.partner.reset(seed=p["card"]["seed"])

    def step(u):
        assert max(abs(u)) <= .8
        _, _, done, limit, _ = a.exchange(u, w.W.motor.MP.FAR_COMMAND)
        assert not limit
        return done

    for u in p["actions"][:start]:
        done = step(np.asarray(u))
        assert not done
    np.testing.assert_array_equal(a.joints[:5], p["obs"][start][2])
    assert w.digest_json(a.events) == w.digest_json([e for e in p["events"] if e["step"] <= start])
    saved = checkpoint(a)
    event = old.event

    def rollout(role, dz):
        saved.restore()
        ref = np.asarray(p["obs"][start][3])
        target = posture(bits, role, r["target"])
        blocked, commands = [], []
        first_q = None
        for t in range(start, at+160):
            if t == receipt and role != "original":
                assert event(a.events, "legal_return", 1, j)["step"] == t
            if t == first:
                first_q = a.joints[:5].tolist()
            if t == at-6 and dz:
                assert event(a.events, "legal_return", -1, j)
                a.ball[2] += dz
            if role == "original":
                cmd = np.array(p["actions"][t])
            else:
                cmd, ref = action(t, receipt, first, r["target"], target, path, at, ref, limits)
            commands.append(cmd.tolist())
            done = step(cmd)
            for left, right, gap in guard.violations(a.data, update=False):
                blocked.append([t+1, str(left), str(right), float(gap)])
            paid = event(a.events, "legal_return", 1, j+1)
            if done or paid:
                break
        else:
            raise RuntimeError("Unresolved trial")
        if role == "original" and not dz:
            assert w.digest_json(a.events) == w.digest_json([e for e in p["events"] if e["step"] <= t+1])
        if role == "common":
            assert commands == archived["actions"]
            assert w.digest_json([e for e in a.events if e["step"] > start]) == w.digest_json(archived["events"])
        same = []
        for k, side in (("legal_return", 1), ("contact", -1), ("legal_return", -1)):
            actual = event(a.events, k, side, j)
            expected = event(p["events"], k, side, j)
            assert expected
            same.append(actual is not None and w.digest_json(actual) == w.digest_json(expected))
        hit = event(a.events, "contact", 1, j)
        valid = all(same) and not blocked and bool(paid)
        return dict(dz=dz, valid=valid, paid=bool(paid), hit=hit, same=same, blocked=blocked,
                    actions=commands, first_q=first_q, end=t+1)

    trials = {}
    for role in ROLES:
        nominal = rollout(role, 0.)
        if role == "original":
            assert nominal["valid"] == r["legal"]
        if role == "common":
            assert not nominal["valid"] and not archived["paid"]
        shifts = [rollout(role, dz) for dz in (-.001, .001)] if nominal["valid"] else []
        trials[role] = dict(nominal=nominal, shifts=shifts)
    return dict(key=[r["player"], r["launch"], j], prior=r["legal"], start=start, first=first,
                receipt=receipt, at=at, bits=bits, trials=trials)


def run(slot):
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[slot]})
    begin = process_time()
    from . import shared_preparation as study, reach_window_prefix as prefix
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt29_arm_clearance as clearance
    old = study.old
    game = old.study.game
    plan = w.G.S.C.NEAR.source.PLAN
    files = {ROOT/"PROTOCOL.md", Path(__file__), plan, game.motor.BANK}
    files.update(Path(m.__file__) for m in (study, study.plan, study.phase, study.paths, old, prefix,
                  game, game.motor, old.stand, clearance, w, w.N, w.W, far, w.G.S.C.speed,
                  game.cap.opening, w.G.S.C.NEAR.local.partner))
    limits = game.motor.Motor(False).limits[:, :5]
    entries = list(study.cases(files))[slot::2]
    known = {}
    for i in range(4):
        for row in study.paths.load(files, study.ROOT/f"case-{i}.json.gz")["rows"]:
            known[row["player"], row["launch"], row["leg"]] = row["trials"]["shared"]
    rows = []
    with (old.stand.arena_context(), w.G.S.C.speed.fast_court(),
          w.W.court(old._read(plan)["ready"]) as (a, _), patch.object(w.N, "S", far),
          w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model, "stock")
        guard = clearance.ArmClearance(a.model)
        a.max_steps = 1000000
        for r, p, start in entries:
            archive = known[r["player"], r["launch"], r["leg"]]
            row = case(a, guard, w, limits, old, prefix.Checkpoint, r, p, start, archive)
            rows.append(row)
            print(slot, row["key"], [v["nominal"]["valid"] for v in row["trials"].values()], flush=True)
    pins = {str(f.resolve().relative_to(Path.cwd())): study.digest(f) for f in files}
    study._write(ROOT/f"part-{slot}.json.gz", dict(rows=rows, cpu=process_time()-begin, pins=pins))


if __name__ == "__main__":
    run(int(sys.argv[1]))
