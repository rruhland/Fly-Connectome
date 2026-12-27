"""CL1802. Reissue common first-packet histories, verify every proposal independently."""
import gzip
import json
import os
from pathlib import Path
from resource import RUSAGE_CHILDREN, RUSAGE_SELF, getrusage
import sys

import numpy as np

from . import table_horizon as model
from .table_horizon import PLAN, ROLES, ROOT

OUT = ROOT / "trials.json.gz"


def cpu():
    return sum(r.ru_utime + r.ru_stime for r in map(getrusage, (RUSAGE_SELF, RUSAGE_CHILDREN)))


def update(memory, origin, u, q, steps, limits):
    measured = np.asarray(q)[:steps]
    path = model.references(origin, np.asarray(u)[:steps-1], limits)
    memory.observe(measured, path)


def movement(b, limits, bank, fixed, pace):
    f, ref, x = (np.asarray(b[k]) for k in ("f", "ref", "x"))
    rate = pace.intent(fixed, x, "full")
    np.testing.assert_array_equal(rate, b["prediction"][2])
    before, current, velocity = pace.pace.begin(rate, b["lead"], ref, limits)
    after = pace.finish(bank, f, ref, current, velocity, limits, b["revision"], "full")
    tape = np.vstack((before, after))
    n = min(len(tape), b["steps"][2])
    np.testing.assert_array_equal(tape[:n], b["rates"][2][:n])
    return np.pad(tape, ((0, model.HORIZON-len(tape)), (0, 0))), before, current, velocity


def grid(t, env, cut, job, replay, tape):
    result = []
    for k in range(-20, 21):
        moved = t.A.shifted(env[2], cut, k*.00005) if k else cut
        out, _, _ = replay.proof(job, env, moved, tape[None])
        result.append(bool(out["legal"][0]))
    return result


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    from . import split_pace_native as cuts, landing_freedom as landing, rally_reuse_screen as source
    from . import braking_credit as job, intercept_memory_trials as direct, first_states as states
    from . import early_reach, rally_transfer, late_meeting_drive as replay
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    assert source.digest(PLAN) == model.LOCK
    assert source.digest(model.TRANSIT) == model.TRANSIT_HASH
    assert all(source.digest(f) == source.LOCKS[f] for f in (source.PRACTICE, source.TEST))
    old = source.read(source.TEST)
    prior = source.read(model.TRANSIT)
    for archive in (old, prior):
        assert all(source.digest(f) == h for f, h in archive["pins"].items())
    files = {PLAN, source.TEST, model.TRANSIT, source.PRACTICE, Path(__file__)}
    files.update(map(Path, old["pins"]))
    files.update(map(Path, prior["pins"]))
    modules = (model, model.flight, source, cuts, landing, direct, job, job.fork,
               early_reach, early_reach.teach, rally_transfer, replay, body,
               cuts.model, cuts.model.pace, cuts.pilot, t, t.A, long)
    files.update(Path(m.__file__) for m in modules)
    bank, excluded, _ = direct.training(files)
    games = source.read(source.PRACTICE)["games"]
    fixed, practice_ids = cuts.model.practice(bank, games)
    assert len(fixed) == 159 and len(practice_ids) == 24
    memory = model.practice(games)
    frozen = memory.weights()
    initial = memory.n
    arm, shift = body.Arm(), landing.engine.load_shift()
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    limits = hand.limits[:, :5]
    budget = rally_transfer.learn(games, limits)[0]["learned"]
    print("initial", initial, "budget", budget, "response", frozen.sum(1), cpu(), flush=True)
    rows = []
    count = 0
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            cases = zip(old["rows"], prior["rows"], cuts.cases(files, states), strict=True)
            for k, (b, previous, (panel, (s, p, tick, j, r, h))) in enumerate(cases):
                assert not s["received"] and not s["latch"] and j
                assert b["id"] not in excluded | practice_ids
                assert (panel, p["card"]["id"], j, r["choice"]["f"]) == (
                    b["panel"], b["id"], b["leg"], b["f"])
                assert h["x"] == b["x"] and h["ref"][:5] == b["ref"]
                assert b["lead"] == r["tick"] - tick and r["revision"] == b["revision"]
                assert (previous["k"], previous["id"], previous["leg"]) == (k, b["id"], j)
                ref = np.asarray(b["ref"])
                f = np.asarray(b["f"])
                idx, w = landing.memory.address(bank[0], f)
                radius = landing.offset(arm, shift, ref, dict(f=f, code=w @ bank[1][idx]))
                assert radius == previous["radius"]
                row = dict(k=k, id=b["id"], panel=panel, leg=j, radius=radius, n=memory.n)
                rows.append(row)
                old_u, before, current, velocity = movement(b, hand.limits, bank, fixed, cuts.model)
                if radius <= .055:
                    update(memory, ref, old_u, b["q"][2], b["steps"][2], limits)
                    continue
                count += 1
                args = (np.zeros_like(hand.actor.gain), s["q"], s["prev"], s["ref"], hand.limits[0])
                cut = long.P.cache._Cut(s["state"], False, args)
                weights = memory.weights()
                tapes = [old_u]
                details = {}
                for role in ROLES:
                    start = cpu()
                    coef = dict(frozen=frozen, update=weights, sync=frozen, ideal=np.zeros_like(frozen))[role]
                    tape, d = model.solve(f, current, velocity, budget, limits, arm, shift,
                                          early_reach.teach.seeds, early_reach.sink, coef,
                                          role == "sync", model.HORIZON - b["lead"])
                    details[role] = dict(**d, use=model.substitute(radius, d), cpu=cpu()-start)
                    tapes.append(np.vstack((before, tape)))
                batch = np.asarray(tapes)
                assert np.max(abs(batch)) <= .8
                assert (batch[:, :b["lead"]] == before).all()
                outcome = cuts.pilot.evaluate(t, job, env, cut, batch)
                assert [x[0] for x in outcome["wins"]] == [x[2] for x in b["wins"]]
                assert outcome["hit"][0] == b["hit"][2]
                assert outcome["steps"][0] == b["steps"][2]
                np.testing.assert_array_equal(outcome["q"][0], b["q"][2])
                row.update(**outcome, details=details, weights=weights.tolist())
                chosen = int(details["update"]["use"])
                update(memory, ref, batch[chosen], outcome["q"][chosen], outcome["steps"][chosen], limits)
                if not b["hit"][0]:
                    for i, role in enumerate(ROLES, 1):
                        if (details[role]["use"] and all(w[i] for w in outcome["wins"])
                                and cpu() < 525):
                            check = grid(t, env, cut, job, replay, batch[i])
                            assert check[0] and check[20] and check[-1]
                            details[role]["grid"] = check
                if count == 1 or count % 10 == 0:
                    print("progress", k, count, round(cpu(), 2), flush=True)
                if cpu() > 560:
                    raise TimeoutError("native allocation exhausted")
    finally:
        arena.close()
        stock.close()
    assert len(rows) == 228 and count == 71
    data = dict(pins=source.pins(files), roles=ROLES, rows=rows, budget=budget.tolist(),
                limits=limits.tolist(), prior=frozen.tolist(), initial=initial,
                final=memory.weights().tolist(), n=memory.n, cpu=cpu())
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    with OUT.open("xb") as stream:
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print("complete", count, memory.n, cpu(), flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
