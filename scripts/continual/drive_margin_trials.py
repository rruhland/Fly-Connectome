"""CL1516. Paired active openings and independent fixed-duration contact windows."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import drive_margin as method, impact_resolution as evaluator

ROOT = method.ROOT
ARMS = ("base", "drive")


def measure(mj, a, tick, respond):
    """Observe all native steps starting at the cue. Retain only the impact window."""
    tape = {}
    original = a._aerodynamics

    def observe():
        original()
        i = round(a.data.time/a.model.opt.timestep)
        if 8*tick <= i < 8*(tick+55):
            tape[i] = (evaluator.state(mj, a.model, a.data, mj.mjtState.mjSTATE_INTEGRATION),
                       evaluator.state(mj, a.model, a.data, mj.mjtState.mjSTATE_USER),
                       a.model.actuator_forcerange.copy())

    with patch.object(a, "_aerodynamics", observe):
        result = respond()
    return result, tape


def changes(player, filters, old, log, active):
    original = player.direct

    def direct(key):
        rate = original(key)
        if not active:
            return rate
        ids, w = old.source.wide.decoder.address(player.acquired[0], key[:6])
        c = old.source.combine(w@player.codes[0][ids], w@player.codes[1][ids], player.selected)
        changed, meta = method.correct(rate, c, key[:6], player, filters)
        log.append(meta)
        return changed
    return patch.object(player, "direct", direct)


def pair(mj, a, flight, history, sensors, old, dz, filters):
    game, leg, p, t, agent, levels, reading = history
    res, env, roi, ready = sensors
    outputs, tapes, observations, edits = {}, {}, {}, []
    for key in ARMS:
        actor = deepcopy(agent)
        with changes(actor.player, filters, old, edits, key == "drive"):
            def respond():
                return old.respond(a, res, env, roi, ready, p, t, actor, levels["carry"], dz)
            result, tape = measure(mj, a, t, respond)
        outputs[key] = result
        tapes[key] = tape
        observations[key] = method.public(actor.player)
    n, stats = old.trial.measure(outputs, res[2])
    if not dz:
        for j, (q, u) in enumerate(outputs["base"]["trajectory"], start=t):
            assert q == p["obs"][j][2] and u == p["actions"][j][:5]
    base, drive = (np.array(outputs[k]["trajectory"])[:n] for k in ARMS)
    different = np.flatnonzero(np.any(base[:, 1] != drive[:, 1], axis=1))
    first = int(different[0]) if len(different) else n
    assert first >= 8 and np.array_equal(base[:min(first+1, n), 0], drive[:min(first+1, n), 0])
    assert not leg and edits
    times = [r["time"] for r in outputs.values() if r["time"] is not None]
    start = round(8*(t+min(times)))-3 if times else None
    for k in ARMS:
        r = stats[k]
        r["public"] = observations[k]
        r["runs"] = {}
        if r["time"] is None or r["exit"] is None:
            continue
        tape = [tapes[k][j] for j in range(start, start+evaluator.WINDOW+1)]
        r["runs"]["1"] = evaluator.replay(mj, a, flight, tape, 1)
        try:
            for f in (8, 16):
                r["runs"][str(f)] = evaluator.replay(mj, a, flight, tape, f)
        except (AssertionError, RuntimeError, ValueError) as error:
            r["unverified"] = repr(error)
        assert r["runs"]["1"]["separation"] == list(r["exit"])
        assert start+r["runs"]["1"]["first"]["sample"]+1 == round(8*(t+r["time"]))
    return dict(game=game, id=p["card"]["id"], height=dz, start=start, prior=reading,
                edits=edits, first=first, common=n, **stats)


def run(pilot=False):
    sys.setrecursionlimit(6000)
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    import mujoco as mj
    from . import fault_stability as old, velocity_window as donor
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi, tt1065_rotary_transfer as body
    from scripts.experimental import tt29_rally_physics as physics
    bench, trial = old.bench, old.trial
    logs = json.loads((evaluator.ROOT/"results.json").read_text())
    assert all(old.cost.prior.digest(p) == h for p, h in logs["pins"].items())
    baseline = {(r["game"], r["height"]):r["carry"] for r in logs["rows"] if not r["leg"]}
    data = bench.base._read(trial.INPUT)
    assert all(old.cost.prior.digest(p) == h for p, h in data["pins"].items())
    files = {Path(__file__), ROOT/"PROTOCOL.md", trial.INPUT, evaluator.ROOT/"results.json",
             donor.trial.SOURCE, *(Path(x.__file__) for x in (method, donor, evaluator, old))}
    ids = {g["points"][0]["card"]["id"] for g in data["games"]}
    filters, count = donor.learn(ids)
    assert count == 8208 and len(ids) == 12
    ready = bench.base._read(env.S.C.NEAR.source.PLAN)["ready"]
    stand = bench.game.game.cap.opening.live.base.stand
    rows = []
    with (patch.object(bench.prior, "DECK", old.source.DECK), bench.context(old.source.Rally),
          stand.arena_context()):
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        bench.game.game.cap.opening.geometry(a.model, "stock")
        a.max_steps = 1000000
        flight = physics.BallFlight(a)
        with (patch.object(witness.N, "S", far), witness.N.course(a),
              env.S.C.NEAR.local.partner.enabled([])):
            for slot in (3, 0, 1, 2):
                player = bench.game.player(body.Arm(), "carry")
                for history in trial.prefixes(player, data["games"], slot):
                    i, j = history[:2]
                    if j or (pilot and i != 3):
                        continue
                    with old.previous.response(a, old.source.LEVELS[i]):
                        for dz in (old.HEIGHTS if 3 <= i < 9 else (0.,)):
                            row = pair(mj, a, flight, history, (res, env, roi, ready), old, dz, filters)
                            if not dz:
                                assert row["base"]["legal"] == bool(data["games"][i]["returns"])
                            if (i, dz) in baseline:
                                ref = baseline[i, dz]
                                assert (row["base"]["sha256"], row["base"]["legal"]) == (ref["motion"], ref["legal"])
                            print(i, row["id"], dz, row["first"], *(row[k]["legal"] for k in ARMS),
                                  round(evaluator.cpu(), 2), flush=True)
                            rows.append(row)
                            if pilot:
                                print(row["edits"])
                                return
    assert len(rows) == 24
    doc = dict(rows=sorted(rows, key=lambda r:r["game"]), cpu=evaluator.cpu(), filters=filters.tolist(),
               pins=old.previous.practice.pins(files))
    with (ROOT/"results.json").open("x") as f:
        json.dump(doc, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    run(sys.argv[1:] == ["--pilot"])
