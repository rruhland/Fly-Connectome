"""CL1936. Counterbalanced transfer across different tasks and changed arms."""
import argparse
from copy import deepcopy
import gzip
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motor_expression_fit as fit, motor_expression as motor
from . import cl1474_pair as windows
from . import split_load_trial as source

ROOT = fit.ROOT
TABLE = Path("artifacts/cl1930_sequence_guard/conservative.json.gz")
DROP = Path("artifacts/cl1925_switch_evidence/mixed")
TRIALS = ROOT/"trials.json.gz"
SUMMARY = ROOT/"summary.json"
FILES = ROOT/"evaluation.sha256"
PANELS = ("stable", "reverse", "late", "absent")
ROLES = ("raw", "full", "cl1928", "reset", "latest", "frozen", "wrong", "silent",
         "isolated", "first_only", "no_speed")
SLOTS = ("first", "second", "switch", "changed_second", "restored", "restored_second")
MODES = ("TBBTTB", "BTTBBT")
FILMS = [DROP/law/f"active-{i}.json.gz" for law in ("constant", "speed") for i in range(24)]


def tables():
    sequences = []
    canonical = set()
    for i, game in source.read(TABLE)["changed"].items():
        for j, point in enumerate(game["points"]):
            obs = point["obs"]
            for k in windows.anchors(obs):
                if k < 16 or k+16 >= len(obs):
                    continue
                ref = np.array([x[3][1:4] for x in obs[k-16:k+17:2]])
                goal = np.rint((ref-ref[:1])/windows.TABLE_UNIT)
                position, velocity = np.zeros((2, 3))
                u = np.zeros((31, 3))
                for t, target in enumerate(goal[1:]):
                    velocity = source.sim.relative_inverse.bounded(
                        target-position, position, velocity, np.zeros(3), 4)
                    position += velocity
                    u[t] = velocity
                if np.any(u) and u.tobytes() not in canonical:
                    sequences.append((f"{i}/{j}/{k}", u))
                    canonical.add(u.tobytes())
    return sequences


def drop(f):
    r, = source.read(f)
    trace = r["trace"]
    j = next((t for t, frame in enumerate(trace) if frame["started"]), None)
    if j is None:
        assert f.name == "active-10.json.gz"
        j = 20
        assert len({tuple(x["issued"]) for x in trace[j-1:j+16]}) == 1
    p = np.array([x["issued"][1:4] for x in trace[j-1:j+16]])*4096/360.
    assert j >= 1 and p.shape == (17, 3) and np.all(np.rint(p) == p)
    return str(f.relative_to(DROP)), np.pad(np.diff(p, axis=0), ((0, 15), (0, 0)))


def plans(generator):
    rng = np.random.default_rng(1936001)
    table = tables()
    rng.shuffle(table)
    assert len(table) >= 48
    tapes = iter(table[:48])
    balls = iter(rng.permutation(len(FILMS)))
    prep = source.read(source.SOURCE)["panels"]["ordinary"]
    ids = iter(rng.permutation(len(prep)))
    for group in range(8):
        pair = source.trial.systems(generator, rng, group)
        for order in MODES:
            for j, (body, task) in enumerate(zip("AABBAA", order, strict=True)):
                key, requested = next(tapes) if task == "T" else drop(FILMS[next(balls)])
                idx = next(ids)
                prefix = np.array(prep[idx]["u"][:8])
                u = source.trial.commands(2.*prefix, requested)
                law, force = pair[body]
                other = force.copy()
                other[(group+j) % 3] = rng.choice([-1., 1.])*rng.uniform(2., 6.)
                yield dict(group=group, order=order, slot=j, body=body, task=task, key=key,
                           nominal=u, requested=requested, law=law, prep_id=idx,
                           stable=force, other=other)


def arm_bank(prior, weights):
    def make(role):
        if role == "raw":
            return source.model.player(prior, "raw")
        if role == "cl1928":
            return source.model.player(prior, "full")
        if role == "no_speed":
            return motor.Arm(prior, np.r_[weights[:2], np.zeros(4)], "full")
        if role == "isolated":
            return {k: make("full") for k in "BT"}
        return motor.Arm(prior, weights, "full" if role == "first_only" else role)
    return {r: make(r) for r in ROLES}


def choose(bank, item):
    roles = []
    for role, actor in bank.items():
        if role == "isolated":
            actor = actor[item["task"]]
        elif role == "first_only" and item["slot"]:
            actor = deepcopy(actor)
        roles.append(actor)
    return roles


def verify_late(law, u, q, delay, force, onset):
    # Recompute the delayed load with a separate integrator for each role.
    for i in range(u.shape[1]):
        pos = np.vstack([np.zeros(3), u[:, i].cumsum(axis=0)])
        actual, velocity, gear = np.zeros((3, 3))
        steps = [actual.copy()]
        for t in range(1, len(pos)):
            command = pos[np.maximum(0, t-delay-law["lag"]), np.arange(3)]*law["gain"]
            gear = np.clip(gear, command-law["slack"], command+law["slack"])
            equilibrium = gear+force if t > onset else gear
            for _ in range(8):
                velocity += (law["omega"]**2*(equilibrium-actual)
                             -2*law["omega"]*law["decay"]*velocity)/8.
                velocity = np.clip(velocity, -law["speed"], law["speed"])
                actual += velocity/8.
            steps.append(np.floor(actual+.5))
        np.testing.assert_array_equal(steps, q[:, i])


def one(item, panel, actors):
    body, j = item["body"], item["slot"]
    u, law, delay = item["nominal"], item["law"], 2*int(body == "B")
    force, onset = item["stable"], 8
    if panel == "late":
        force, onset = item["other"], 10
    if panel == "reverse" and j % 2:
        force = -force
    if panel == "absent":
        force = np.zeros(3)
    start = np.zeros((len(actors), 3))
    pos, y, sensed, writes = [start], [start], [start], []
    v, gear = start.copy(), start.copy()
    for t, raw in enumerate(u):
        if t < 8:
            step = np.broadcast_to(raw, start.shape)
        else:
            if t == 8:
                for actor in actors:
                    actor.begin(u[:8], np.stack(sensed)[:, 0])
            step = np.stack([a.act(raw, holding=t >= 24) for a in actors])
        pos.append(pos[-1]+step)
        writes.append(step)
        x, v, gear = source.sim.simulate_step(pos, y[-1], v, gear, delay, law,
                                               force if t >= onset else 0.)
        y.append(x)
        sensed.append(np.floor(x+.5))
        if t >= 8:
            for a, reading in zip(actors, sensed[-1], strict=True):
                a.receive(reading)
    for a in actors:
        a.end()
    writes, q = np.stack(writes), np.stack(sensed)
    if panel == "late":
        verify_late(law, writes, q, delay, force, onset)
    else:
        source.sim.validate(writes, q, u, law, delay, force)
    target = source.trial.plant(law, u, delay, np.zeros(3))
    np.testing.assert_array_equal(writes[:, 0], u)
    assert abs(writes.cumsum(0)).max() <= 34 and abs(writes[8:].cumsum(0)).max() <= 34
    assert abs(writes).max() <= 8 and abs(np.diff(writes, axis=0, prepend=0.)).max() <= 4
    vel = writes[8:]
    energy = (vel**2).sum(-1).cumsum(0)+(np.maximum(0., abs(vel)-4.)**2).sum(-1)
    assert np.all(energy <= energy[:, :1]) and not vel[17:].any()
    assert np.all(vel[16] == np.sign(vel[15])*np.maximum(0., abs(vel[15])-4.))
    return dict(**item, load=force, onset=onset, delay=delay, u=vel, q=q[8:],
                actual=np.stack(y)[8:], target=target[8:])


def desk(prior):
    memory = source.model.JointMemory(prior)
    bias = motor.Forecast()
    rows = []
    for r in source.read(source.SOURCE)["desk"]:
        u, y = np.array(r["u"]), np.diff(r["q"], axis=0)
        predictions = {name: np.array(r["predictions"][role])[:, 0]
                       for name, role in (("cl1867", "full"), ("copy", "copy"))}
        for mode in ("carry", "reset"):
            m = memory if mode == "carry" else source.model.JointMemory(prior)
            f = bias if mode == "carry" else motor.Forecast()
            m.begin()
            seq = []
            for step, delta in zip(u, y, strict=True):
                seq.append(f.predict(m, step))
                f.observe(m, delta)
            m.finish()
            for key in seq[0]:
                predictions[mode+"_"+key] = np.stack([s[key] for s in seq])
        rows.append(dict(id=r["id"], actual=y, predictions=predictions))
    return rows


def training_check(prior, weights):
    result = []
    for item in fit.training():
        if item["slot"] == 0:
            actors = [source.model.player(prior, "raw"), motor.Arm(prior, weights, "full"),
                      source.model.player(prior, "full")]
        nominal = np.vstack([item["prefix"], np.array(item["u"])[:, 0]])
        exp = {k: item[k] for k in ("group", "slot", "body", "task", "key")}
        exp.update(law={k: np.array(v) for k, v in item["law"].items()}, u=nominal,
                   force=np.array(item["load"]))
        row = source.sim.play(exp, "combined", actors)
        np.testing.assert_array_equal(row["q"][:, 2], np.array(item["q"])[:, 1])
        np.testing.assert_array_equal(row["u"][:, 2], np.array(item["u"])[:, 1])
        result.append(row)
    return result


def run():
    from . import table_observer  # noqa: F401  legacy import order
    from . import response_library_sim as generator
    prior = source.old.prior(source.read(source.LIB)["models"]["broad"])
    weights = np.array(json.loads(fit.FIT.read_text())["best"]["weights"])
    training = training_check(prior, weights)
    desk_rows = desk(prior)
    panels = {k: [] for k in PANELS}
    for item in plans(generator):
        if item["slot"] == 0:
            banks = {k: arm_bank(prior, weights) for k in PANELS}
        for k in PANELS:
            panels[k].append(one(item, k, choose(banks[k], item)))
        if item["slot"] == 5:
            print(item["group"], item["order"], process_time(), flush=True)
    return dict(pins=source.digest(FILES), roles=ROLES, panels=panels, desk=desk_rows,
                practice=training)


def subsets(rows):
    out = {"all": rows, "moving": [r for r in rows if np.any(r["requested"])]}
    for i, name in enumerate(SLOTS):
        out[name] = [r for r in rows if r["slot"] == i]
    for task in "TB":
        out[task] = [r for r in rows if r["task"] == task]
        for key in ("second", "changed_second", "restored", "restored_second"):
            out[key+"_"+task] = [r for r in out[key] if r["task"] == task]
    return out


def summarize(data):
    rows = data["desk"]
    report = dict(desk={k: source.recorded(seq) for k, seq in (
        ("41", rows[:1]), ("42_50", rows[1:10]), ("51", rows[10:11]), ("51_58", rows[10:]))})
    with patch.object(source.score, "windows", lambda group: dict(all=group)):
        report["practice"] = source.score.analyze(data["practice"], ROLES[:3])["all"]
    with patch.object(source.score, "windows", subsets):
        report["panels"] = {k: source.score.analyze(rows, ROLES) for k, rows in data["panels"].items()}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    source.verify()
    fit.lock(FILES, [fit.FIT, fit.PINS, TABLE, windows.__file__, __file__,
                     ROOT/"INACTIVE.md", *FILMS], record)
    data = run()
    raw = source.trial.encode(data)
    if record:
        with TRIALS.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0, compresslevel=5))
    else:
        assert raw == gzip.decompress(TRIALS.read_bytes())
    fit.save(SUMMARY, summarize(data), record)
    print("CPU", process_time())


if __name__ == "__main__":
    main()
