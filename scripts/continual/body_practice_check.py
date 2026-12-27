"""Independent mixed comparison of the original one-read brake under budget."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_practice_trials as trials
from . import body_practice_followup as prior
from . import body_practice_stop as stop
from .body_practice_speed import Limited, charge

ROOT = trials.ROOT
SOURCES = ROOT / "brake_sources.json"
ROLES = (*trials.ROLES, "immediate", "terminal_replay")


def players(models, goal):
    actors = trials.players(models, goal)[:2]
    for role in trials.motor.ROLES:
        key = {"generic": "random", "narrow": "narrow"}.get(role, "broad")
        actors.append(trials.Probe(Limited(models[key], goal, role, immediate=False)))
    actors.append(trials.Probe(Limited(models["broad"], goal)))
    return actors


def replay(study, law, d):
    # Evaluator-only: force the smallest legal first brake for this prefix.
    u = d["u"][:, 2:3].copy()
    prev = u[15]
    u[16] = np.sign(prev)*np.maximum(0., abs(prev)-4.)
    assert not u[17:].any()
    state = np.zeros((1, 3, 4))
    q, v, g = np.zeros((3, 1, 3))
    positions = [q.copy()]
    for step in u:
        state[:, :, 1:] = state[:, :, :-1].copy()
        state[:, :, 0] += step
        q, v, g = study.advance(law, state, q, v, g)
        positions.append(q.copy())
    actual = np.stack(positions)
    enc = np.floor(actual+.5)
    np.testing.assert_array_equal(study.sim.test_motion(law, u[:, 0]), enc[:, 0])
    np.testing.assert_array_equal(actual[:17], d["actual"][:17, 2:3])
    for k, extra in (("u", u), ("q", enc), ("actual", actual)):
        d[k] = np.concatenate([d[k], extra], axis=1)
    tape = d["u"]
    cost = np.cumsum((tape*tape).sum(-1), axis=0) + charge(tape) - (tape*tape).sum(-1)
    assert (cost[:, 2:] <= cost[:, :1]).all()
    assert abs(np.diff(tape, axis=0)).max() <= 4 and abs(tape.cumsum(0)).max() <= 34


def run(study):
    library = trials.read(trials.PREVIOUS)
    models = {k: np.array(v) for k, v in library["models"].items()}
    goal = models["narrow"].mean(0)
    files = []
    prep = [study.measured(study.action.read("varied", i, files))[0] for i in range(24)]
    pins = trials.verify()
    assert all(str(f) in pins for f in files)
    held = study.sim.requests()[1]
    assert [k for k, _ in held] == library["held"]
    rng = np.random.default_rng(1854002)
    rows = []
    for h in range(24):
        actors = players(models, goal)
        schedule = trials.SCHEDULES[h % 4]
        pair = trials.mixed_bodies(study.sim, rng, h)
        indices = iter(rng.choice(len(held), len(schedule)//2, replace=False))
        for j, body in enumerate(schedule):
            i = int(rng.integers(len(prep)))
            table = (j + h//4) % 2 == 0
            key, cmd = held[next(indices)] if table else ("other", study.sim.random_path(rng))
            d = study.play(actors, pair[body], cmd, prep[i], goal)
            replay(study, pair[body], d)
            # The terminal replay shares every early receipt with the original.
            early = [a.forecasts for a in actors]
            rows.append(dict(h=h, j=j, key=key, prep=i, peak=np.max(abs(prep[i].cumsum(0))),
                             schedule=schedule, prior=actors[2].actor.weight,
                             predictions=np.stack([*early, early[2]], axis=1),
                             **{k: d[k] for k in ("u", "q", "actual", "request", "target")}))
        if (h + 1) % 6 == 0:
            print(h+1, "histories", round(process_time(), 2), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "brake.json.gz")
    args = parser.parse_args()
    trials.verify()
    for key, value in json.loads(prior.SOURCES.read_text()).items():
        if trials.digest(key) != value:
            raise ValueError(f"Changed source {key}")
    files = [prior.SOURCES, ROOT/"BRAKE.md", ROOT/"speed_summary.json", stop.__file__, __file__]
    pins = {str(Path(f).resolve().relative_to(Path.cwd())): trials.digest(f) for f in files}
    if args.pin:
        with SOURCES.open("x") as f:
            json.dump(pins, f, indent=2, sort_keys=True)
            f.write("\n")
        return
    if pins != json.loads(SOURCES.read_text()):
        raise ValueError("Brake sources changed")
    if args.output.exists():
        raise FileExistsError(args.output)
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import body_tracking_score as study
    rows = run(study)
    study.prior.write(args.output, dict(roles=ROLES, sources=trials.digest(SOURCES),
                                        panels={"brake": rows}))
    print("CPU seconds", round(process_time(), 2), flush=True)


if __name__ == "__main__":
    main()
