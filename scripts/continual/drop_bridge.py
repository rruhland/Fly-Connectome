"""CL1483. Separate simulated calibration from the next first-drop experiment."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

ROOT = Path("artifacts/cl1483_drop_bridge")
LOCK = "e8bb080aad63f49e66ef6efae3268e3343483426211538825bb7b5e4a4f4926c"
SOURCE = Path("artifacts/cl1442_renew_motion/cl1420/vision/local")
DONORS = [Path(f"artifacts/cl916_smooth_recovery/new-{i}.json.gz") for i in range(4)]
STEP = 360/4096
ROLES = ("table", "generic", "exchange")


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time() + r.ru_utime + r.ru_stime


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def original(g):
    row = read(SOURCE / f"part-{g}.json.gz")[0]
    assert row["seed"] == 142001 + 9*g and not row["offer"]
    return row


def endings(games):
    quota = np.zeros(3, int)
    for game_id, game in enumerate(games):
        offset = 0
        for point in game["points"]:
            ref = np.rint(np.degrees([v[3][1:4] for v in point["obs"]])/STEP).astype(int)
            req = [r for r in game["requests"] if offset <= r["tick"] < offset+len(ref)]
            for j, item in enumerate(req):
                if "recovery" not in item:
                    continue
                last = req[j+1]["tick"]-offset if j+1 < len(req) else len(ref)-1
                for k in range(item["recovery"]-offset, last-5):
                    d = np.diff(ref[k:k+7:2], axis=0)
                    if abs(d).max() > 8 or abs(d[0]).max() < 2 or d[-1].any():
                        continue
                    active = (abs(d[0]) >= 4) & (quota < 2)
                    if active.any():
                        quota += active
                        yield dict(game=game_id, tick=k+offset, changes=d.tolist())
                        if (quota == 2).all():
                            return
                    break
            offset += len(ref)
    raise ValueError("Insufficient recovery endings")


def commands(records, generic=False):
    blocks = []
    for item in records:
        v = np.cumsum(item["changes"], axis=0)
        forward = np.rint(np.outer([1/3, 2/3, 1], v[-1])) if generic else v
        backward = np.vstack((forward[1::-1], np.zeros(3)))
        blocks.extend([forward, backward, np.zeros((8, 3))])
    u = np.pad(np.vstack(blocks), ((0, 0), (1, 1)))
    assert abs(u).max() <= 34 and abs(np.diff(u, axis=0, prepend=0)).max() <= 8
    return (STEP*u).tolist()


# The evaluator reproduces the complete actuator, including the recurring
# disturbance. Only the three public encoder fields leave this process.
NODE = """
require('./scripts/continual/elbow_actuator.cjs').install();
const {session} = require('./scripts/continual/session_play.cjs');
const {sign, mechanics, paths} = JSON.parse(require('node:fs').readFileSync(0));
console.log(JSON.stringify(paths.map(commands => {
  const r = {pause:true, sign, mechanics, commands};
  return session(r)(r).warm.map(x=>x.encoder.slice(1,4));
})));
"""


def actuate(row, mechanics, pair):
    history = row["warm"] + row["idle"] + row["prefix"]["prep"] + row["trace"]
    packet = dict(sign=row["sign"], mechanics=mechanics,
                  paths=[[s["issued"] for s in history], *pair])
    replay, *observed = json.loads(subprocess.check_output(
        ["node", "-e", NODE], input=json.dumps(packet), text=True))
    assert replay == [s["encoder"] if len(s["encoder"]) == 3 else s["encoder"][1:4]
                      for s in history]
    return observed


def fit(profile, commands, encoders):
    tape = [(i*1000/30, u[1:4], q) for i, (u, q) in enumerate(zip(commands, encoders, strict=True))]
    profile.follow(tape)
    return profile.model.w.reshape(3, 8).copy()


def calibrate(base, samples):
    pair = [commands(samples, generic) for generic in (False, True)]
    travel = [abs(np.diff(u, axis=0, prepend=0)).sum(0) for u in pair]
    np.testing.assert_array_equal(*travel)
    setup = []
    for g in range(4):
        row = original(g)
        with base.condition("cl1420", "vision") as run, run.setup(g):
            mechanics = run.play.job.run.alternate(g)
        measured = actuate(row, mechanics, pair)
        w, generic = [fit(base.SimulationProfile(), u, q)
                      for u, q in zip(pair, measured, strict=True)]
        weights = dict(table=w.tolist(), generic=generic.tolist(), exchange=w[[1, 0, 2]].tolist(),
                       frozen=base.SimulationProfile().model.w.reshape(3, 8).tolist())
        setup.append(dict(seed=row["seed"], measured=measured, weights=weights))
    return dict(samples=samples, commands=pair, setups=setup)


def drop(base, g, role, weights):
    class First(base.SimulationProfile):
        def __init__(self, saved=None):
            super().__init__(saved)
            assert saved is None
            self.model.w[:] = np.ravel(weights)

    path = ROOT / f"{role}-{g}.json.gz"
    assert not path.exists()
    with (patch.object(base, "SimulationProfile", First),
          base.condition("cl1420", "vision") as run, run.setup(g)):
        offers = run.play.offers
        with (patch.object(run.play, "offers", lambda i: [next(iter(offers(i)))]),
              patch.object(run.play, "path", lambda i: path)):
            run.play.generate(g)
    row, = read(path)
    assert row["local_body"] == np.array(weights)[:, :3].sum(1).tolist()
    assert row["seed"] == 142001+9*g
    return path


def generate():
    assert digest(ROOT / "PROTOCOL.md") == LOCK
    from . import renew_motion as base
    samples = list(endings(s["game"] for p in DONORS for s in read(p)["rows"]))
    data = calibrate(base, samples)
    with (ROOT / "calibration.json").open("x") as f:
        print(json.dumps(data, allow_nan=False), file=f)
    print("Calibration complete", samples, cpu(), flush=True)
    with (ROOT / "cost.jsonl").open("x") as log:
        for role, g in ([(r, g) for g in range(4) for r in ROLES[:2]]
                        + [("exchange", g) for g in range(4)]):
            if cpu() > 155:
                break
            path = drop(base, g, role, data["setups"][g]["weights"][role])
            rec = dict(file=path.name, sha256=digest(path), cpu=cpu())
            print(json.dumps(rec), file=log, flush=True)
            print(rec, flush=True)


if __name__ == "__main__" and sys.argv[1:] == ["--record"]:
    generate()
