"""CL1811. Cross public direct readouts between two development panels."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import contact_rethink_direct as actor
from .contact_rethink_search import native, cpu, source, model, values


def main():
    if actor.OUT.exists():
        raise FileExistsError(actor.OUT)
    from . import split_pace_native as cuts, first_states as states
    from . import late_meeting_drive as replay, braking_credit as job
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    assert source.digest(actor.PLAN) == actor.LOCK and source.digest(model.OUT) == actor.search.PILOT
    files, _, previous = native.inputs()
    files.update((actor.PLAN, model.OUT, Path(__file__), Path(actor.__file__), Path(actor.search.__file__)))
    pilots = {r["k"]: r for r in source.read(model.OUT)["rows"]}
    survey = source.read(source.TEST)["rows"]
    bank = source.bank()
    fixed, ids = cuts.model.practice(bank, source.read(source.PRACTICE)["games"])
    assert ids.isdisjoint(r["id"] for r in survey)
    core, = os.sched_getaffinity(0)
    assert core == 3
    arena, hand, sim, stock, guard = job.engine.access.setup(t, core, np.zeros(3))
    env = long, sim, arena
    limits = hand.limits[:, :5]
    rows, cases = [], {}
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for k, b, a, cut in native.cases(files, hand, long, cuts, states, previous, survey):
                f = np.asarray(b["f"])
                if not actor.eligible(f, a["radius"]):
                    continue
                cases[k] = (b, cut)
                base = native.old.movement(b, hand.limits, bank, fixed, cuts.model)[0]
                np.testing.assert_array_equal(base, pilots[k]["tape"][0])
                time = actor.clock(bank, f)
                batch = actor.commands(base, b["lead"], f, time, limits, np.arange(97))
                np.testing.assert_array_equal(batch[0], base)
                assert (batch[:, :b["lead"]] == base[:b["lead"]]).all() and np.max(abs(batch)) <= .8
                wins, hits = [], []
                for dz in (0., -.001, .001):
                    moved = t.A.shifted(arena, cut, dz) if dz else cut
                    with patch.object(job.engine.native.advance, "LEAD", 40):
                        d, _ = job.engine.native.advance.extended(arena, sim, moved, False, batch)
                    wins.append(d["legal"].astype(bool).tolist())
                    hits.append((d["approach"][:, 18] == 1).tolist())
                    if dz == 0:
                        details = {key: values(d[key]) for key in ("approach", "exit", "landing")}
                assert [w[0] for w in wins] == [w[0] for w in a["wins"]]
                rows.append(dict(k=k, id=b["id"], game=b["game"], leg=b["leg"], panel=b["panel"],
                                 f=b["f"], time=time, wins=wins, hits=hits, **details))
                if len(rows) % 4 == 0:
                    print("practice", k, len(rows), round(cpu(), 2), flush=True)
            for r in rows:
                k = r["k"]
                b, cut = cases[k]
                f = np.asarray(b["f"])
                other = [z for z in rows if z["panel"] != r["panel"]]
                assert other and all(z["id"] != r["id"] for z in other)
                practice = actor.train(other)
                ids = [actor.choose(practice, f, role) for role in actor.ROLES]
                choices, idx = np.unique(ids, return_inverse=True)
                base = native.old.movement(b, hand.limits, bank, fixed, cuts.model)[0]
                batch = actor.commands(base, b["lead"], f, actor.clock(bank, f), limits, choices)
                test = native.evaluate(t, job, env, cut, replay, batch)
                for j, choice in enumerate(choices):
                    for key in ("wins", "hits"):
                        assert [w[j] for w in test[key]] == [w[choice] for w in r[key]]
                    for key in ("approach", "exit", "landing"):
                        assert test[key][j] == r[key][choice]
                np.testing.assert_array_equal(test["q"][0], pilots[k]["q"][0])
                r.update(chosen=ids, idx=idx.tolist(), test=test)
                if r["wins"][0][0] != r["wins"][0][ids[1]]:
                    r["grid"] = []
                    for j in idx[:2]:
                        check = native.old.grid(t, env, cut, job, replay, batch[j])
                        assert [check[h] for h in (20, 0, 40)] == [w[j] for w in test["wins"]]
                        r["grid"].append(check)
                print("test", k, ids, np.array(r["wins"])[0, ids].astype(int), round(cpu(), 2), flush=True)
    finally:
        arena.close()
        stock.close()
    native.save(actor.OUT, dict(rows=rows, pins=source.pins(files), roles=actor.ROLES,
                               options=actor.options().tolist(), limits=limits.tolist(), cpu=cpu()))


if __name__ == "__main__":
    sys.setrecursionlimit(6500)
    main()
