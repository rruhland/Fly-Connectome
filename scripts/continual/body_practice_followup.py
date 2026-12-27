"""CL1854 speed control. New histories only, same tasks and actor interface."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_practice_trials as first
from . import body_practice_speed as speed
from . import body_practice_score as score

ROOT = first.ROOT
ROLES = (*first.ROLES, "uncapped", "brake", "budget")
SOURCES = ROOT / "speed_sources.json"


def players(models, goal):
    result = first.players(models, goal)[:2]
    for role in first.motor.ROLES:
        key = {"generic": "random", "narrow": "narrow"}.get(role, "broad")
        result.append(first.Probe(speed.Limited(models[key], goal, role)))
    result.append(first.Probe(first.motor.Controller(models["broad"], goal)))
    for kwargs in ({"limit": False}, {"immediate": False}):
        result.append(first.Probe(speed.Limited(models["broad"], goal, **kwargs)))
    return result


def verify(u):
    # Check the cumulative constraint for every prefix independently of the actor.
    cost = np.cumsum((u * u).sum(-1), axis=0) + (np.maximum(0., abs(u)-4.)**2).sum(-1)
    capped = [i for i, r in enumerate(ROLES) if r not in ("raw", "cl1851", "uncapped", "brake")]
    assert np.all(cost[:, capped] <= cost[:, :1])
    assert not u[17:, 2:].any()


def run(study):
    source = first.read(first.PREVIOUS)
    models = {k: np.array(v) for k, v in source["models"].items()}
    goal = models["narrow"].mean(0)
    files = []
    prep = [study.measured(study.action.read("varied", i, files))[0] for i in range(24)]
    pins = first.verify()
    assert all(str(f) in pins for f in files)
    held = study.sim.requests()[1]
    assert [k for k, _ in held] == source["held"]
    rng = np.random.default_rng(1854001)
    rows = []
    for h in range(24):
        actors = players(models, goal)
        schedule = first.SCHEDULES[h % 4]
        pair = first.mixed_bodies(study.sim, rng, h)
        indices = iter(rng.choice(len(held), len(schedule)//2, replace=False))
        for j, body in enumerate(schedule):
            i = int(rng.integers(len(prep)))
            table = (j + h//4) % 2 == 0
            key, cmd = held[next(indices)] if table else ("other", study.sim.random_path(rng))
            d = study.play(actors, pair[body], cmd, prep[i], goal)
            verify(d["u"])
            rows.append(dict(h=h, j=j, key=key, prep=i, peak=np.max(abs(prep[i].cumsum(0))),
                             schedule=schedule, prior=actors[2].actor.weight,
                             predictions=np.stack([a.forecasts for a in actors], axis=1),
                             **{k: d[k] for k in ("u", "q", "actual", "request", "target")}))
        if (h + 1) % 6 == 0:
            print(h+1, "histories", round(process_time(), 2), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "speed.json.gz")
    args = parser.parse_args()
    first.verify()
    files = [first.SOURCES, ROOT/"SPEED.md", ROOT/"summary.json", first.__file__,
             speed.__file__, score.__file__, __file__]
    pins = {str(Path(f).resolve().relative_to(Path.cwd())): first.digest(f) for f in files}
    if args.pin:
        with SOURCES.open("x") as f:
            json.dump(pins, f, indent=2, sort_keys=True)
            f.write("\n")
        return
    if pins != json.loads(SOURCES.read_text()):
        raise ValueError("Speed sources changed")
    if args.output.exists():
        raise FileExistsError(args.output)
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import body_tracking_score as study
    rows = run(study)
    study.prior.write(args.output, dict(roles=ROLES, sources=first.digest(SOURCES),
                                        panels={"fresh": rows}))
    print("CPU seconds", round(process_time(), 2), flush=True)


if __name__ == "__main__":
    main()
