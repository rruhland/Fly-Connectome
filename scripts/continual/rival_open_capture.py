"""CL2024. Restore the opening's native state only on historically triggered shots."""
from pathlib import Path
from unittest.mock import patch
import json
import sys

import numpy as np

from . import rival_open as policy
from . import rally_reuse_screen as base

ROOT = Path("artifacts/cl2024_rival_open")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "7ecb6ddfca20803f0b2c61855ca1b0937f9679ded9185fea3c34cea2b4b865c7"
PATHS = {1987: "cl1987_rival_settle", 1993: "cl1993_rival_confirm",
         930: "cl930_pace_games/original/live-1.json.gz",
         914: "cl914_stroke_replication/carry/live-0.json.gz"}


def games(panel, files):
    path = ROOT.parent / PATHS[panel]
    if panel in (1987, 1993):
        for i in range(24):
            src = path / f"settle-{i}.json.gz"
            files.add(src)
            g = base.read(src)
            assert g["i"] == i
            yield g["game"]
    else:
        files.add(path)
        yield from base.read(path)["games"]


def openings(panels, files):
    for panel in panels:
        for i, g in enumerate(games(panel, files)):
            p = next(pt for pt in g["points"] if pt["offers"])
            r = g["requests"][0]
            cue = r["tick"] - sum(len(pt["obs"]) for pt in g["points"][:p["point_index"]])
            detect = policy.Onset()
            start = guess = None
            for k, observation in enumerate(p["obs"][:cue]):
                guess = detect.update(observation[1])
                if guess is not None:
                    start = k
                    break
            assert not np.any(p["actions"][:cue])
            yield (panel, i), p, r, cue, start, guess


def capture(panels, name, extra=()):
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt1432_long_cut as long
    from . import intercept_games as study
    from .rally_rebuild_teacher import cpu, pins
    assert __debug__ and base.digest(PLAN) == LOCK
    target = ROOT / f"cuts-{name}.npz"
    assert not target.exists()
    stock = study.game.game.cap.opening
    stand = stock.live.base.stand
    install = w.G.S.C.NEAR.source.PLAN
    ready = json.loads(install.read_bytes())["ready"]
    files = {Path(__file__), PLAN, install, *extra}
    files.update(Path(m.__file__) for m in (policy, policy.arrival_clock, base, w, w.W, w.N,
                                            w.G.S.C.speed, far, study, stand, stock, long,
                                            long.P.cache, long.P.V, long.P.T))
    selected, rows = [], []
    for index, p, r, cue, start, guess in openings(panels, files):
        win = bool(p["placements"]["delivered"][0]["near_landed"])
        rows.append(dict(index=index, card=p["card"]["id"], win=win, cue=cue, start=start))
        if start is not None:
            selected.append((index, p, cue, start))
    print(len(rows), len(selected), [x[0] for x in selected], flush=True)
    states = []
    with (stand.arena_context(), w.G.S.C.speed.fast_court(), w.W.court(ready) as (a, _),
          patch.object(w.N, "S", far), w.N.course(a), w.G.S.C.NEAR.local.partner.enabled([])):
        stock.geometry(a.model, "stock")
        a.max_steps = 1000000
        m = long.P.T.motor("prior")
        for index, p, cue, start in selected:
            a.launch(p["shot"], card=p["card"])
            a.partner.reset(seed=p["card"]["seed"])
            last = None
            for t in range(cue + 1):
                q = a.joints.copy()
                np.testing.assert_array_equal(q[:5], p["obs"][t][2])
                if t in (start, cue):
                    ref = a.data.ctrl[a._arm_ids[1][2]].copy()
                    np.testing.assert_allclose(ref[:5], p["obs"][t][3], atol=1e-10, rtol=0.)
                    args = (np.zeros_like(m.actor.gain), q, last, ref, m.limits[0])
                    cut = long.P.cache._Cut.capture(a, args)
                    states.append(dict(index=[*index,t], state=cut.state, received=cut.received,
                                       q=q, prev=last, ref=ref, latch=long.P.V.table_contact(p["events"], t)))
                if t == cue:
                    break
                last = q
                _, _, end, cap, _ = a.exchange(np.array(p["actions"][t]), w.W.motor.MP.FAR_COMMAND)
                assert not end and not cap
            assert w.digest_json(a.events) == w.digest_json([x for x in p["events"] if x["step"] <= cue])
            print(index, cue-start, round(cpu(), 2), flush=True)
    assert len(rows) == 24 * len(panels) and len(set(r["card"] for r in rows)) == len(rows)
    with target.open("xb") as f:
        np.savez_compressed(f, **{k:np.stack([x[k] for x in states]) for k in states[0]} if states else {})
    files.add(target)
    with target.with_suffix(".json").open("x") as f:
        json.dump(dict(rows=rows, panels=panels, cpu=cpu(), pins=pins(files)), f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    assert sys.argv[1] == "development"
    capture((1987, 1993), "development")
