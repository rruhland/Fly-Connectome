"""CL1858. Challenge the unchanged motor with additional delayed compliance."""
import argparse
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import movement_horizon_trials as trial, movement_horizon_score as score
from .movement_horizon_trials import ROOT, source

PINS = ROOT/"challenge_sources.json"


def flex(rng):
    return rng.uniform(.18, .38, 3), rng.uniform(.5, .9, 3), rng.uniform(.25, .55, 3)


def replay(law, elastic, u):
    """Independent command replay with a matrix held for eight fractional steps."""
    mix, omega, damping = elastic
    transition = []
    for w, z in zip(omega, damping, strict=True):
        c, d = 1.-2.*z*w/8., w*w/8.
        step = np.array([[1.-d/8., c/8., d/8.], [-d, c, d], [0., 0., 1.]])
        transition.append(np.linalg.matrix_power(step, 8))
    transition = np.stack(transition)
    tape = np.concatenate([np.zeros_like(u[:1]), u.cumsum(0)])
    q, v, g = np.zeros((3, *u.shape[1:]))
    mode = np.zeros((*q.shape, 3))
    out = [q.copy()]
    for k in range(1, len(tape)):
        index = np.maximum(0, k - law["lag"])
        target = tape[index, :, np.arange(3)].T * law["gain"]
        g = np.clip(g, target-law["slack"], target+law["slack"])
        for _ in range(8):
            v += (law["omega"]**2*(g-q)-2*law["decay"]*law["omega"]*v)/8.
            v = np.clip(v, -law["speed"], law["speed"])
            q += v/8.
        mode[:, :, 2] = q
        mode = np.einsum("aij,naj->nai", transition, mode)
        out.append(q*(1.-mix) + mode[:, :, 0]*mix)
    return np.stack(out)


def play(study, actors, law, elastic, cmd, prep, goal):
    prior = replay(law, elastic, prep[:, None])
    prepared = prep, np.floor(prior[1:, 0]+.5)
    for a in actors:
        a.reset(prepared)
    mix, omega, damping = elastic
    target = np.zeros((len(actors), 3, 4))
    q, v, g, z, dz = np.zeros((5, len(actors), 3))
    out, actual, enc = [], [q.copy()], [q.copy()]
    for request in cmd:
        du = np.stack([a.act(x, request) for a, x in zip(actors, enc[-1], strict=True)])
        target[:, :, 1:] = target[:, :, :-1].copy()
        target[:, :, 0] += du
        q, v, g = study.advance(law, target, q, v, g)
        for _ in range(8):
            dz += (omega**2*(q-z) - 2*damping*omega*dz)/8.
            z += dz/8.
        actual.append((1.-mix)*q + mix*z)
        enc.append(np.floor(actual[-1]+.5))
        out.append(du)
    for a, x in zip(actors, enc[-1], strict=True):
        a.end(x)
    u = np.stack(out)
    check = replay(law, elastic, u)
    np.testing.assert_allclose(check, actual, rtol=0., atol=1.e-10)
    np.testing.assert_array_equal(np.floor(check+.5), enc)
    assert abs(u).max() <= 8 and abs(u.cumsum(0)).max() <= 34
    assert abs(np.diff(u, axis=0, prepend=0.)).max() <= 4
    nominal = np.einsum("tij,ij->ti", study.sim.model.window(cmd), goal).cumsum(0)
    return dict(u=u, q=np.stack(enc), actual=np.stack(actual), request=cmd, target=nominal)


def run(study):
    raw = source.read(source.PREVIOUS)
    models = {k: np.array(v) for k, v in raw["models"].items()}
    goal = models["narrow"].mean(0)
    files = []
    prep = [study.measured(study.action.read("varied", i, files))[0] for i in range(24)]
    pins = source.verify()
    assert all(str(f) in pins for f in files)
    held = study.sim.requests()[1]
    assert [k for k, _ in held] == raw["held"]
    rng = np.random.default_rng(1858002)
    rows = []
    for h in range(24):
        actors = trial.players(models, trial.ROLES)
        schedule = source.SCHEDULES[h % 4]
        pair = source.mixed_bodies(study.sim, rng, h)
        elastic = {body: flex(rng) for body in "AB"}
        indices = iter(rng.choice(len(held), len(schedule)//2, replace=False))
        cuts = rng.choice(np.arange(6, 16), 8, replace=False)
        for j, body in enumerate(schedule):
            i = int(rng.integers(len(prep)))
            n = int(cuts[j])
            period = 0
            if (j + h//4) % 2 == 0:
                key, cmd = held[next(indices)]
            else:
                period = int(rng.choice([3, 4, 7]))
                key, cmd = "other", trial.generic(rng, period)
            request = np.pad(cmd[:n], ((0, 15), (0, 0)))
            d = play(study, actors, pair[body], elastic[body], request, prep[i], goal)
            trial.validate(d, n)
            rows.append(dict(h=h, j=j, key=key, period=period, cut=n, schedule=schedule,
                             prep=i, peak=np.max(abs(prep[i].cumsum(0))),
                             monitor=np.stack([a.forecasts for a in actors[1:3]]),
                             correction=np.stack(actors[2].corrections), **d))
        if (h+1) % 6 == 0:
            print(h+1, "histories", round(process_time(), 2), flush=True)
    return rows


def verify(pin=False):
    if trial.sources() != json.loads(trial.PINS.read_text()):
        raise ValueError("Original sources changed")
    files = [trial.PINS, Path(__file__), Path(score.__file__), ROOT/"CHALLENGE.md",
             ROOT/"pilot.json.gz", ROOT/"test.json.gz", ROOT/"summary.json"]
    hashes = {str(f.resolve().relative_to(Path.cwd())): source.digest(f) for f in files}
    if pin:
        with PINS.open("x") as f:
            json.dump(hashes, f, indent=2, sort_keys=True)
            f.write("\n")
    elif hashes != json.loads(PINS.read_text()):
        raise ValueError("Changed challenge sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT/"challenge.json.gz")
    args = parser.parse_args()
    verify(args.pin)
    if args.pin:
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import body_tracking_score as study
    rows = run(study)
    study.prior.write(args.output, dict(sources=source.digest(PINS), roles=trial.ROLES, rows=rows))
    print("CPU seconds", round(process_time(), 2), flush=True)


if __name__ == "__main__":
    main()
