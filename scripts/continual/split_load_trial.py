"""CL1928. Alternate public requests, separating every role's response and commands."""
import argparse
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import body_surprise as old, body_surprise_trials as trial
from . import body_surprise_play as sim, body_surprise_results as score
from . import split_load as model

ROOT = Path("artifacts/cl1928_split_load")
SOURCE = trial.ROOT/"results.json.gz"
LIB = Path("artifacts/cl1849_response_library/results.json.gz")
BOUNCE = Path("artifacts/cl1916_recognize_motion/mixed/speed")
PINS = ROOT/"sources.sha256"
RESULT = ROOT/"results.json.gz"
SUMMARY = ROOT/"summary.json"
ROLES = ("raw", "full", "cl1867", "reset", "latest", "persistent", "redraw",
         "frozen", "wrong", "skip_bounce", "endpoint")
PANELS = ("stable", "reversed", "independent", "absent")
SLOTS = ("first", "bounce", "table_return", "switch", "changed_table", "restored", "probe")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def verify(pin=False):
    paths = [Path(m.__file__).resolve().relative_to(Path.cwd())
             for m in (old, trial, sim, score, model, sim.control, sim.relative_inverse,
                       sim.body_practice_speed, score.earlier)]
    paths += [SOURCE, LIB, ROOT/"PROTOCOL.md", Path(__file__).resolve().relative_to(Path.cwd()),
              Path("scripts/continual/response_library_sim.py"),
              Path("scripts/continual/body_surprise_score.py"),
              *(BOUNCE/f"active-{i}.json.gz" for i in range(24))]
    assert digest(SOURCE) == "33c2d09a525889d4a5c45fd0986341a0d7df8128b5cfa34a59acbf90efed7b64"
    assert digest(LIB) == "9ca9307eecde097006c974b8d2103f164e040beb121565544c0e0e783236f9f8"
    data = "".join(f"{digest(p)}  {p}\n" for p in sorted(paths))
    if pin:
        with PINS.open("x") as f:
            f.write(data)
    if PINS.read_text() != data:
        raise ValueError("A locked input changed")


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def bounce(i):
    record, = read(BOUNCE/f"active-{i}.json.gz")
    trace = record["trace"]
    start = next(k for k, t in enumerate(trace) if t["started"])
    positions = np.array([r["issued"][1:4] for r in trace[start-1:start+16]])*4096/360
    assert start and positions.shape == (17, 3) and np.equal(positions, np.rint(positions)).all()
    return np.pad(np.diff(positions, axis=0), ((0, 15), (0, 0)))


def roster(source, generator):
    past = source["panels"]["ordinary"]
    table = [r for r in past if r["key"] != "other"]
    rng = np.random.default_rng(1928001)
    t = iter(rng.permutation(len(table))[:48])
    drop = iter(rng.permutation(24))
    prep = iter(rng.permutation(len(past))[:72])
    for h in range(12):
        pair = trial.systems(generator, rng, h)
        for j, (body, task) in enumerate(zip("AAABBA", "TBTBTT", strict=True)):
            if task == "T":
                r = table[next(t)]
                key, requested = r["key"], np.array(r["u"])[trial.PREP:]
            else:
                i = next(drop)
                key, requested = f"bounce-{i}", bounce(i)
            idx = next(prep)
            prefix = np.array(past[idx]["u"][:trial.PREP])
            u = trial.commands(2.*prefix, requested)
            np.testing.assert_array_equal(u[:trial.PREP], prefix)
            law, stable = pair[body]
            changed = rng.choice([-1., 1.], 3)*rng.uniform(2., 6., 3)
            exp = dict(group=h, slot=j, schedule="AAABBA", body=body, task=task,
                       key=key, prefix_id=idx, u=u, requested=requested, law=law)
            if j == 0:
                first = exp, stable, changed
            yield exp, stable, changed
        yield dict(first[0], slot=6), first[1], first[2]


def movement(actors, item, panel):
    exp, stable, independent = item
    force = dict(stable=stable, independent=independent, absent=np.zeros(3),
                 reversed=stable)[panel]
    players = actors.copy()
    if exp["task"] == "B":
        # An otherwise identical learner updates within the movement, then discards it.
        k = ROLES.index("skip_bounce")
        players[k] = deepcopy(actors[k])
    law = "reversed" if panel == "reversed" and exp["slot"] < 6 else "combined"
    return sim.play(dict(exp, force=force), law, players)


def desk(rows, prior):
    learners = {r: model.JointMemory(prior, r) for r in model.MODES}
    result = []
    for r in rows:
        q, u = np.array(r["q"]), np.array(r["u"])
        y = np.diff(q, axis=0)
        p = {name: np.array(r["predictions"][role])[:, 0] for name, role in
             (("cl1867", "full"), ("copy", "copy"))}
        for role, memory in learners.items():
            memory.begin()
            predictions = []
            for issued, outcome in zip(u, y, strict=True):
                predictions.append(memory.predict(issued))
                memory.observe(outcome)
            memory.finish()
            p[role] = np.stack(predictions)
        result.append(dict(id=r["id"], actual=y, predictions=p))
    return result


def run():
    # Use the original arm generator at execution only.
    from . import table_observer  # noqa: F401  legacy import order
    from . import response_library_sim as generator
    source = read(SOURCE)
    prior = old.prior(read(LIB)["models"]["broad"])
    rows = {k: [] for k in PANELS}
    for item in roster(source, generator):
        slot = item[0]["slot"]
        if not slot:
            players = {p: [model.player(prior, role) for role in ROLES] for p in PANELS}
        for panel, trials in rows.items():
            trials.append(movement(players[panel], item, panel))
        if slot == 6:
            print("history", item[0]["group"]+1, "CPU", process_time(), flush=True)
    return dict(pins=digest(PINS), roles=ROLES, panels=rows, desk=desk(source["desk"], prior))


def recorded(rows):
    out = {}
    for role in rows[0]["predictions"]:
        pred = [np.array(r["predictions"][role]) for r in rows]
        target = [np.array(r["actual"]) for r in rows]
        error = [abs(x-y) for x, y in zip(pred, target, strict=True)]
        sign = [np.sign(np.floor(x[2, 0]+.5)) == np.sign(y[2, 0])
                for x, y in zip(pred, target, strict=True)]
        out[role] = dict(first=np.mean([a[0] for a in error]),
                         early=np.mean([a[:5] for a in error]),
                         axes=np.mean([a[:5] for a in error], axis=(0, 1)),
                         all=np.mean([a.mean() for a in error]),
                         shoulder_sign=sum(sign), shoulder=[x[2, 0] for x in pred])
    return out


def summarize(data):
    rows = data["desk"]
    result = dict(desk={k: recorded(r) for k, r in (("41", rows[:1]), ("42_50", rows[1:10]),
                                                    ("51_58", rows[10:]), ("51", rows[10:11]))},
                  panels={})

    def windows(group):
        main = [r for r in group if r["slot"] < 6]
        return dict(all=main, **{key: [r for r in group if r["slot"] == i]
                                for i, key in enumerate(SLOTS)})

    # The original scorer uses a different fixed schedule. Supply only our windows.
    with patch.object(score, "windows", windows):
        for panel, group in data["panels"].items():
            result["panels"][panel] = score.analyze(group, ROLES)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--pin", action="store_true")
    args.add_argument("--record", action="store_true")
    options = parser.parse_args()
    verify(options.pin)
    if options.pin:
        return
    data = run()
    verify()
    raw = trial.encode(data)
    summary = trial.encode(summarize(data), indent=2)
    if options.record:
        with RESULT.open("xb") as out:
            out.write(gzip.compress(raw, compresslevel=5, mtime=0))
        with SUMMARY.open("xb") as out:
            out.write(summary)
    else:
        assert raw == gzip.decompress(RESULT.read_bytes())
        assert summary == SUMMARY.read_bytes()
    print("CPU", process_time())


if __name__ == "__main__":
    main()
