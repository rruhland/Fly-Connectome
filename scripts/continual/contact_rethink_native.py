"""CL1811. Native evaluation of a single optical fit per design and shot."""
import gzip
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import contact_rethink as model, table_horizon_native as old, rally_reuse_screen as source
from .contact_rethink import ROLES, OUT
from .table_horizon_native import cpu


def inputs():
    locks = {model.PLAN: model.LOCK, model.GRID: model.GRID_SHA, old.OUT: model.PRIOR_SHA}
    locks.update({p: source.LOCKS[p] for p in (source.TEST, source.PRACTICE)})
    assert all(source.digest(k) == v for k, v in locks.items())
    grid = json.loads(model.GRID.read_bytes())
    zero = set(grid["full"]["ceilings"]["plus_teacher"]["zero"])
    previous = source.read(old.OUT)
    files = set(locks) | {Path(m.__file__) for m in (model, old, source)} | {Path(__file__)}
    for k, v in previous["pins"].items():
        assert source.digest(k) == v
        files.add(Path(k))
    assert previous["roles"][2] == "sync" and len(zero) == 15
    return files, zero, previous


def evaluate(t, job, env, cut, replay, batch):
    assert np.max(abs(batch)) <= .8 and batch.shape[1:] == (72, 5)
    wins, hits = [], []
    for dz in (0., -.001, .001):
        moved = t.A.shifted(env[2], cut, dz) if dz else cut
        out, q, steps = replay.proof(job, env, moved, batch)
        if not dz:
            result = dict(steps=steps, q=q.tolist(), tape=batch.tolist(),
                          **{k: [replay.finite(row) for row in out[k]]
                             for k in ("approach", "exit", "landing")})
        wins.append(out["legal"].astype(bool).tolist())
        hits.append((out["approach"][:, 18] == 1).tolist())
    return dict(**result, wins=wins, hits=hits)


def cases(files, hand, long, cuts, states, previous, survey):
    for k, ((panel, (s, p, tick, j, r, h)), b, a) in enumerate(
            zip(cuts.cases(files, states), survey, previous["rows"], strict=True)):
        assert a["k"] == k and (a["panel"], a["id"], a["leg"]) == (panel, p["card"]["id"], j)
        assert (b["panel"], b["id"], b["leg"]) == (panel, p["card"]["id"], j)
        if "wins" not in a:
            continue
        assert not s["received"] and not s["latch"] and j
        assert b["x"] == h["x"] and b["ref"] == h["ref"][:5]
        assert r["tick"]-tick == b["lead"] and b["f"] == r["choice"]["f"]
        args = (np.zeros_like(hand.actor.gain), s["q"], s["prev"], s["ref"], hand.limits[0])
        yield k, b, a, long.P.cache._Cut(s["state"], False, args)


def save(path, payload):
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    with path.open("xb") as stream:
        stream.write(gzip.compress(raw, compresslevel=4, mtime=0))
    print("wrote", path, round(cpu(), 2), flush=True)


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    from . import split_pace_native as cuts, first_states as states
    from . import late_meeting_drive as replay, braking_credit as job, early_reach
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body

    files, zero, previous = inputs()
    survey = source.read(source.TEST)["rows"]
    games = source.read(source.PRACTICE)["games"]
    bank = source.bank()
    fixed, ids = cuts.model.practice(bank, games)
    assert ids.isdisjoint(r["id"] for r in survey)
    weights = model.motion.practice(games).weights()
    np.testing.assert_array_equal(weights, previous["prior"])
    files.update((body.MODEL, job.engine.forecast.optics.gap.DATA, long.C.L.F.CPP))
    arm, shift = body.Arm(), job.engine.load_shift()
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    limits = hand.limits[:, :5]
    np.testing.assert_array_equal(limits, previous["limits"])
    env = long, sim, arena
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for k, b, a, cut in cases(files, hand, long, cuts, states, previous, survey):
                f = np.asarray(b["f"])
                initial, prefix, ref, last = old.movement(b, hand.limits, bank, fixed, cuts.model)
                ticks = 72-b["lead"]
                z = np.array([a["details"]["sync"]["code"]])
                fields = model.motion.fields(z, 60.*f[2], np.asarray(previous["budget"]))
                sync = model.motion.trajectory(ref, last, ticks, *(v[0] for v in fields), limits)
                batch = [initial, np.vstack((prefix, sync))]
                fitted = {}
                for kind in ROLES[2:]:
                    tape, fit = model.solve(kind, f, ref, last, ticks, limits, arm, shift, weights,
                                            early_reach.teach.seeds, early_reach.sink)
                    fitted[kind] = fit
                    batch.append(np.vstack((prefix, tape)))
                batch = np.array(batch)
                assert (batch[:, :b["lead"]] == prefix).all()
                d = evaluate(t, job, env, cut, replay, batch)
                row = dict(k=k, id=b["id"], panel=b["panel"], leg=b["leg"], game=b["game"],
                           lead=b["lead"], f=b["f"], fit=fitted, **d, grid={})
                for i, ix in enumerate((0, 3)):
                    n = d["steps"][i]
                    np.testing.assert_array_equal(batch[i, :n], a["rates"][ix][:n])
                    np.testing.assert_array_equal(d["q"][i], a["q"][ix])
                    assert d["steps"][i] == a["steps"][ix] and d["hits"][0][i] == a["hit"][ix]
                    assert [w[i] for w in d["wins"]] == [w[ix] for w in a["wins"]]
                if k in zero:
                    for i in (2, 3):
                        if d["wins"][0][i]:
                            check = old.grid(t, env, cut, job, replay, batch[i])
                            assert [check[j] for j in (20, 0, 40)] == [w[i] for w in d["wins"]]
                            row["grid"][ROLES[i]] = check
                rows.append(row)
                if k in zero or len(rows) % 10 == 0:
                    print(k, "zero" if k in zero else "-", d["hits"][0], d["wins"][0],
                          np.round([fit["loss"] for fit in fitted.values()], 2), round(cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    assert len(rows) == 71
    save(OUT, dict(rows=rows, zero=sorted(zero), pins=source.pins(files),
                   roles=ROLES, limits=limits.tolist(), cpu=cpu()))


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
