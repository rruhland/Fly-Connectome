"""CL1802 follow-up. Native intervention and public observation history per role."""
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from . import table_horizon_native as native, table_horizon_direct as policy
from .table_horizon_direct import ROLES, model, PLAN, LOCK
from .table_horizon_native import cpu, ROOT, update

OUT = ROOT / "direct.json.gz"
OBSERVERS = ("carry", "clip", "reset")


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    from . import split_pace_native as cuts, rally_reuse_screen as source
    from . import braking_credit as job, intercept_memory_trials as direct, first_states as states
    from . import late_meeting_drive as replay, rally_transfer
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body

    assert source.digest(PLAN) == LOCK
    assert all(source.digest(f) == source.LOCKS[f] for f in (source.PRACTICE, source.TEST))
    old = source.read(source.TEST)
    assert all(source.digest(f) == h for f, h in old["pins"].items())
    files = {PLAN, source.TEST, source.PRACTICE, Path(__file__), body.MODEL,
             job.engine.forecast.optics.gap.DATA, *map(Path, old["pins"])}
    modules = (policy, policy.legacy, native, model, model.flight, source, cuts, direct, job, job.fork,
               replay, body, cuts.model, cuts.model.pace, cuts.pilot, t, t.A, long, rally_transfer)
    files.update(Path(m.__file__) for m in modules)
    bank, excluded, _ = direct.training(files)
    games = source.read(source.PRACTICE)["games"]
    fixed, practice_ids = cuts.model.practice(bank, games)
    assert len(fixed) == 159 and len(practice_ids) == 24
    initial = model.practice(games)
    memories = {role: deepcopy(initial) for role in OBSERVERS}
    arm, shift = body.Arm(), job.engine.load_shift()
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    limits = hand.limits[:, :5]
    budget = rally_transfer.learn(games, limits)[0]["learned"]
    rows = []
    count = 0
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            cases = zip(old["rows"], cuts.cases(files, states), strict=True)
            for k, (b, (panel, (s, p, tick, j, r, h))) in enumerate(cases):
                assert not s["received"] and not s["latch"] and j
                assert b["id"] not in excluded | practice_ids
                assert (panel, p["card"]["id"], j, r["choice"]["f"]) == (
                    b["panel"], b["id"], b["leg"], b["f"])
                assert h["x"] == b["x"] and h["ref"][:5] == b["ref"]
                assert b["lead"] == r["tick"] - tick and r["revision"] == b["revision"]
                if j == 1:
                    memories["reset"] = deepcopy(initial)
                ref, f = np.asarray(b["ref"]), np.asarray(b["f"])
                info = cuts.model.target.inputs(bank, arm, shift, f, ref, limits)
                radius = float(np.linalg.norm(info[-1][0]))
                row = dict(k=k, id=b["id"], panel=panel, leg=j, radius=radius,
                           n={role: mem.n for role, mem in memories.items()})
                rows.append(row)
                old_u, before, current, velocity = native.movement(b, hand.limits, bank, fixed, cuts.model)
                if radius <= .055:
                    for mem in memories.values():
                        update(mem, ref, old_u, b["q"][2], b["steps"][2], limits)
                    continue
                count += 1
                args = (np.zeros_like(hand.actor.gain), s["q"], s["prev"], s["ref"], hand.limits[0])
                cut = long.P.cache._Cut(s["state"], False, args)
                tapes = [old_u]
                details = {}
                for role in ROLES:
                    start = perf_counter_ns()
                    coef = memories.get(role, initial).weights()
                    tape, d = policy.decision(role, bank, cuts.model, f, ref, current, velocity,
                                              model.HORIZON-b["lead"], limits, arm, shift, budget, coef)
                    ms = (perf_counter_ns() - start)/1.e6
                    details[role] = dict(**d, ms=ms, use=True, coef=coef.tolist())
                    tapes.append(np.vstack((before, tape)))
                batch = np.asarray(tapes)
                assert np.max(abs(batch)) <= .8 and (batch[:, :b["lead"]] == before).all()
                outcome = cuts.pilot.evaluate(t, job, env, cut, batch)
                assert [x[0] for x in outcome["wins"]] == [x[2] for x in b["wins"]]
                assert outcome["hit"][0] == b["hit"][2]
                assert outcome["steps"][0] == b["steps"][2]
                np.testing.assert_array_equal(outcome["q"][0], b["q"][2])
                row.update(**outcome, details=details)
                for role, mem in memories.items():
                    i = 1 + ROLES.index(role)
                    update(mem, ref, batch[i], outcome["q"][i], outcome["steps"][i], limits)
                if not outcome["wins"][0][0] and all(w[1] for w in outcome["wins"]):
                    row["grid"] = [native.grid(t, env, cut, job, replay, tape) for tape in batch[:2]]
                if count == 1 or count % 10 == 0:
                    print("progress", k, count, round(cpu(), 2), flush=True)
                if cpu() > 320:
                    raise TimeoutError("exceeded allowance")
    finally:
        arena.close()
        stock.close()
    assert len(rows) == 228 and count == 71
    data = dict(pins=source.pins(files), roles=ROLES, rows=rows, budget=budget.tolist(),
                limits=limits.tolist(), prior=initial.weights().tolist(), initial=initial.n,
                final={role: mem.weights().tolist() for role, mem in memories.items()}, cpu=cpu())
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    with OUT.open("xb") as stream:
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print("complete", count, cpu(), flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
