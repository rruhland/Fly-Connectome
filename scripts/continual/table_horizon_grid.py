"""CL1802. Reissue each fixed movement throughout the height interval."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import table_horizon_crossing as prior
from .table_horizon_native import ROOT, OUT, cpu
from .table_horizon_crossing import source

PLAN = ROOT / "GRID.md"
LOCK = "892d411c9644cede25b8b3aeba1ecd19049e37c3d02146c627ccc2630934c40d"
GRID = ROOT / "grid.json"


def main():
    assert not GRID.exists() and source.digest(PLAN) == LOCK
    from . import split_pace_native as cuts, first_states as states
    from . import late_meeting_drive as drive, braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t

    files = {PLAN, OUT, prior.INPUT, prior.OUT, Path(__file__)}
    from scripts.experimental import tt1065_rotary_transfer as body
    from . import table_horizon_direct as direct
    control, teacher = map(source.read, (prior.INPUT, OUT))
    crossing = json.loads(prior.OUT.read_bytes())
    old = source.read(source.TEST)["rows"]
    bank = source.bank()
    arm, shift = body.Arm(), job.engine.load_shift()
    budget, limits = np.asarray(teacher["budget"]), np.asarray(teacher["limits"])
    for d in (teacher, control, crossing):
        assert all(source.digest(k) == v for k, v in d["pins"].items())
        files.update(map(Path, d["pins"]))
    selected = {r["k"] for r in crossing["rows"] if r["chosen"]["carry"]}
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            order = sorted(enumerate(cuts.cases(files, states)), key=lambda x: x[0] not in selected)
            for k, (panel, (s, p, tick, j, r, h)) in order:
                a, b = control["rows"][k], teacher["rows"][k]
                assert a["k"] == b["k"] == k and a["leg"] == b["leg"] == j
                assert a["id"] == b["id"] == p["card"]["id"]
                if "wins" not in a:
                    continue
                assert not s["received"] and not s["latch"] and j
                args = (np.zeros_like(hand.actor.gain), s["q"], s["prev"], s["ref"], hand.limits[0])
                cut = long.P.cache._Cut(s["state"], False, args)
                cases = [(a, 0), (a, -1), (b, 3)]
                assert teacher["roles"][2] == "sync" and control["roles"][-1] == "legacy"
                # Archive rates stop at each nominal termination. Rebuild the
                # complete intended commands for cases that continue longer.
                base = old[k]
                f, origin = np.asarray(base["f"]), np.asarray(base["ref"])
                lead = base["lead"]
                rate = np.asarray(base["prediction"][2])
                prefix, ref, last = cuts.model.pace.begin(rate, lead, origin, limits)
                original = cuts.model.finish(bank, f, origin, ref, last, limits, base["revision"], "full")
                n = 72-lead
                legacy, _ = direct.decision("legacy", bank, cuts.model, f, origin, ref, last, n,
                                             limits, arm, shift, budget, None)
                z = np.array([b["details"]["sync"]["code"]])
                vals = direct.model.fields(z, 60*f[2], budget)
                sync = direct.model.trajectory(ref, last, n, *(v[0] for v in vals), limits)
                early = np.pad(original, ((0, n-len(original)), (0, 0)))
                tape = np.stack([np.vstack((prefix, tail)) for tail in (early, legacy, sync)])
                for u, (x, i) in zip(tape, cases, strict=True):
                    used = x["steps"][i]
                    np.testing.assert_array_equal(u[:used], x["rates"][i][:used])
                assert np.max(abs(tape)) <= .8
                wins = []
                for n in range(-20, 21):
                    shifted = t.A.shifted(arena, cut, n*.00005) if n else cut
                    out, _, _ = drive.proof(job, (long, sim, arena), shifted, tape)
                    won = out["legal"].astype(bool).tolist()
                    if n in (0, -20, 20):
                        assert won == [x["wins"][(0, -20, 20).index(n)][i] for x, i in cases]
                    wins.append(won)
                rows.append(dict(k=k, panel=panel, id=a["id"], leg=j, choose=k in selected, wins=wins))
                if len(rows) % 5 == 0:
                    print(len(rows), round(cpu(), 2), flush=True)
                if cpu() > 375:
                    break
    finally:
        arena.close()
        stock.close()
    with GRID.open("x") as stream:
        json.dump(dict(rows=rows, pins=source.pins(files), cpu=cpu()), stream, separators=(",", ":"))
        stream.write("\n")
    print("grid", len(rows), cpu(), flush=True)


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
