"""CL1529. Recover only missing public histories under exact motion fingerprints."""
from copy import deepcopy
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import drive_margin as method, impact_resolution as cost

ROOT = Path("artifacts/cl1529_filtered_drive_delivery")


def digest(tape):
    return sha256(np.asarray(tape, dtype=float).tobytes()).hexdigest()


def recover(a, env, res, point, request, saved, filters):
    """Use the archived original recovery switch only on an exact full match."""
    tick = request["tick"]
    recovery = request["recovery"]
    meta, = saved["edits"]
    edit = meta["scale"]*(method.pulse(filters, meta["at"], 46)*np.array(meta["direction"]))
    _, _, stride, lo, hi = res
    a.launch(point["shot"], card=point["card"])
    a.partner.reset(seed=point["card"]["seed"])
    initial = np.array(point["obs"][0][3])
    ref = initial.copy()
    tape = []
    for t in range(tick+saved["drive"]["steps"]):
        if t < tick:
            u = np.array(point["actions"][t][:5])
        else:
            u = (np.clip(np.array(point["actions"][t][:5])+edit[t-tick], -.8, .8)
                 if t < recovery else np.clip((initial-ref)/stride[:5], -.8, .8))
            tape.append([a.joints[:5].tolist(), u.tolist()])
        ref = np.clip(ref+stride[:5]*u, lo[:5], hi[:5])
        _, _, done, cap, _ = a.exchange(np.r_[u, 0.], env.S.MP.FAR_COMMAND)
        assert not cap
        if done:
            break
    return tape


def run():
    sys.setrecursionlimit(6000)
    core = max(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {core})
    from . import fault_stability as old, drive_margin_trials as trial
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi, tt1065_rotary_transfer as body
    bench = old.bench
    prior = method.ROOT/"results.json"
    doc = json.loads(prior.read_text())
    data = bench.base._read(old.trial.INPUT)
    assert all(old.cost.prior.digest(p) == v for x in (doc, data) for p, v in x["pins"].items())
    nominal = [r for r in doc["rows"] if r["height"] == 0.]
    ready = bench.base._read(env.S.C.NEAR.source.PLAN)["ready"]
    files = {prior, old.trial.INPUT, Path(__file__), Path(trial.__file__), ROOT/"PROTOCOL.md"}
    stand = bench.game.game.cap.opening.live.base.stand
    rows = []
    with (patch.object(bench.prior, "DECK", old.source.DECK), bench.context(old.source.Rally),
          stand.arena_context()):
        env.S.C.worker([core])
        a, res = env.S.M.WORLD[0]
        bench.game.game.cap.opening.geometry(a.model, "stock")
        a.max_steps = 1000000
        with (patch.object(witness.N, "S", far), witness.N.course(a),
              env.S.C.NEAR.local.partner.enabled([])):
            for i, (game, saved) in enumerate(zip(data["games"], nominal, strict=True)):
                request = game["requests"][0]
                point, = game["points"]
                tick = request["tick"]
                original = [[point["obs"][j][2], point["actions"][j][:5]]
                            for j in range(tick, tick+saved["base"]["steps"])]
                assert digest(original) == saved["base"]["sha256"] and saved["game"] == i
                with old.previous.response(a, old.source.LEVELS[i]):
                    tape = recover(a, env, res, point, request, saved, np.array(doc["filters"]))
                    active = digest(tape) != saved["drive"]["sha256"]
                    if active:
                        player = bench.game.player(body.Arm(), "carry")
                        histories = old.trial.prefixes(player, data["games"], i%4)
                        _, _, _, t, agent, levels, _ = next(h for h in histories if h[:2] == (i, 0))
                        actor = deepcopy(agent)
                        with trial.changes(actor.player, np.array(doc["filters"]), old, [], True):
                            result = old.respond(a, res, env, roi, ready, point, t, actor, levels["carry"], 0.)
                        tape = result["trajectory"]
                    assert digest(tape) == saved["drive"]["sha256"]
                    print(i, active, round(cost.cpu(), 2), flush=True)
                    rows.append(dict(game=i, id=saved["id"], active=active, tape=tape))
    report = dict(rows=rows, cpu=cost.cpu(), pins=old.previous.practice.pins(files))
    with (ROOT/"tapes.json.gz").open("xb") as out:
        out.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    run()
