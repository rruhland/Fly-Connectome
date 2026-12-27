"""CL1858. Reproduce CL1854, then interrupt independent movements without notice."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_practice_trials as source, movement_horizon as motor

ROOT = Path("artifacts/cl1858_movement_horizon")
PINS = ROOT/"sources.json"
ARCHIVE = source.ROOT/"brake.json.gz"
PILOT = ("raw", "cl1854", "full", "nominal_trim", "wrong_trim", "fixed")
ROLES = (*PILOT, "reset", "latest", "frozen", "erase", "narrow", "generic", "timing_only")


def sources():
    pins = source.verify()
    for f in [Path(__file__), Path(motor.__file__), ROOT/"PROTOCOL.md", ARCHIVE,
              source.SOURCES, "scripts/continual/body_practice_speed.py",
              "scripts/continual/body_practice_score.py", "scripts/continual/body_practice_check.py"]:
        key = Path(f).resolve().relative_to(Path.cwd()).as_posix()
        pins[key] = source.digest(key)
    return pins


def generic(rng, period):
    """Same bounded goal pursuit as CL1849 with a different change interval."""
    u = []
    position = np.zeros(3)
    step = np.zeros(3)
    for k in range(16):
        if k % period == 0:
            target = rng.uniform(-30., 30., 3)
        step = source.motor.bounded(.4*(target-position), position, step, np.zeros(3), 4)
        position += step
        u.append(step)
    return np.stack(u)


def players(models, roles):
    goal = models["narrow"].mean(0)
    actors = [source.old.Tracker(models["broad"], goal, "bare")]
    for role in roles[1:]:
        family = {"narrow": "narrow", "generic": "random"}.get(role, "broad")
        actors.append(motor.Horizon(models[family], goal, role))
    return actors


def validate(d, cut, old=None):
    u = d["u"]
    cost = (u*u).sum(-1).cumsum(0) + (np.maximum(0., abs(u)-4.)**2).sum(-1)
    assert np.all(cost[:, 1:] <= cost[:, :1])
    assert not u[cut+1:].any()
    if old is not None:
        for k in ("request", "target"):
            np.testing.assert_array_equal(d[k], old[k])
        for k in ("u", "actual", "q"):
            np.testing.assert_array_equal(d[k][:, :2], np.asarray(old[k])[:, [0, 2]])


def run(study, roles, inputs, reuse):
    models, prep, held = inputs
    archived = source.read(ARCHIVE)["panels"]["brake"] if reuse else None
    goal = models["narrow"].mean(0)
    rng = np.random.default_rng(1854002 if reuse else 1858001)
    rows = []
    for h in range(24):
        actors = players(models, roles)
        schedule = source.SCHEDULES[h % 4]
        pair = source.mixed_bodies(study.sim, rng, h)
        indices = iter(rng.choice(len(held), len(schedule)//2, replace=False))
        cuts = [16]*8 if reuse else rng.choice(np.arange(6, 16), 8, replace=False)
        for j, body in enumerate(schedule):
            i = int(rng.integers(len(prep)))
            n = int(cuts[j])
            period = 0
            if (j + h//4) % 2 == 0:
                key, cmd = held[next(indices)]
            else:
                key = "other"
                period = 5 if reuse else int(rng.choice([3, 4, 7]))
                cmd = study.sim.random_path(rng) if reuse else generic(rng, period)
            # A new zero request is the only indication the stream has stopped.
            request = np.pad(cmd[:n], ((0, 15), (0, 0)))
            d = study.play(actors, pair[body], request, prep[i], goal)
            old = archived[len(rows)] if reuse else None
            validate(d, n, old)
            if old is not None:
                assert (key, i) == (old["key"], old["prep"])
            rows.append(dict(h=h, j=j, key=key, period=period, cut=n, schedule=schedule,
                             prep=i, peak=np.max(abs(prep[i].cumsum(0))),
                             # First index separates CL1854 from the new controller.
                             monitor=np.stack([a.forecasts for a in actors[1:3]]),
                             correction=np.stack(actors[2].corrections),
                             **{k: d[k] for k in ("request", "target", "u", "actual", "q")}))
        if (h+1) % 6 == 0:
            print(h+1, "histories", round(process_time(), 2), flush=True)
    return rows


def gate(rows):
    early = np.mean([abs(np.asarray(r["q"])[1:6] - np.asarray(r["target"])[:5, None]).mean((0, 2))
                     for r in rows], axis=0)
    travel = np.mean([abs(np.diff(np.asarray(r["actual"])[r["cut"]:], axis=0)).sum(0).max(-1)
                      for r in rows], axis=0)
    return dict(early=early, travel=travel, passed=bool(early[2] < early[0] and travel[2] < travel[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pin", "pilot", "test"])
    parser.add_argument("--directory", type=Path, default=ROOT)
    args = parser.parse_args()
    pins = sources()
    if args.stage == "pin":
        with PINS.open("x") as f:
            json.dump(pins, f, sort_keys=True, indent=2)
            f.write("\n")
        return
    if pins != json.loads(PINS.read_text()):
        raise ValueError("Study sources changed")
    pilot = args.stage == "pilot"
    roles = PILOT if pilot else ROLES
    history = None
    if not pilot:
        path = args.directory/"pilot.json.gz"
        earlier = source.read(path)
        assert earlier["sources"] == source.digest(PINS)
        history = source.digest(path)
        if not gate(earlier["rows"])["passed"]:
            roles = PILOT[:3]  # The two monitored prefixes only, no additional interventions.
    dst = args.directory/(args.stage+".json.gz")
    if dst.exists():
        raise FileExistsError(dst)
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import body_tracking_score as study
    files = []
    prep = [study.measured(study.action.read("varied", i, files))[0] for i in range(24)]
    assert all(str(f) in pins for f in files)
    library = source.read(source.PREVIOUS)
    held = study.sim.requests()[1]
    assert [k for k, _ in held] == library["held"]
    models = {k: np.array(v) for k, v in library["models"].items()}
    rows = run(study, roles, (models, prep, held), pilot)
    print(gate(rows), flush=True)
    study.prior.write(dst, dict(roles=roles, sources=source.digest(PINS), previous=history, rows=rows))
    print("CPU seconds", round(process_time(), 2), flush=True)


if __name__ == "__main__":
    main()
