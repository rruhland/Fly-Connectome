"""CL1867. Closed-loop direct tracking on a new matched development panel."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import body_surprise_action as control, body_surprise_trials as study
from . import body_surprise as learner, body_practice_speed, relative_inverse
from .body_surprise_trials import PREP, ROOT

PANELS = ("ordinary", "delayed", "combined", "reversed")


def simulate_step(positions, actual, velocity, gear, delay, law, load):
    """All roles evolve separately, sharing only the external setup."""
    cursor = np.maximum(0, len(positions)-1-law["lag"]-delay)
    target = np.stack([positions[j][:, a] for a, j in enumerate(cursor)], axis=1)*law["gain"]
    gear = target + np.clip(gear-target, -law["slack"], law["slack"])
    for _ in range(8):
        acceleration = law["omega"]**2*(gear+load-actual)-2*law["decay"]*law["omega"]*velocity
        velocity = np.clip(velocity+acceleration/8., -law["speed"], law["speed"])
        actual = actual+velocity/8.
    return actual, velocity, gear


def validate(u, q, nominal, law, delay, load):
    """Independent scalar-by-role replay against the prediction-study plant."""
    np.testing.assert_array_equal(u[:, 0], nominal)
    assert np.max(abs(u.cumsum(0))) <= 34
    assert np.max(abs(u[PREP:].cumsum(0))) <= 34
    assert np.max(abs(u)) <= 8 and np.max(abs(np.diff(u, axis=0, prepend=0.))) <= 4
    assert not u[PREP+17:].any()
    active = u[PREP:]
    energy = (active**2).sum(2).cumsum(0)
    energy += (np.maximum(0., abs(active)-4.)**2).sum(2)
    assert np.all(energy <= energy[:, :1])
    for j in range(u.shape[1]):
        np.testing.assert_array_equal(study.plant(law, u[:, j], delay, load), q[:, j])


def play(exp, panel, actors):
    u, law = exp["u"], exp["law"]
    body = exp["body"]
    delay = 2 if body == "B" and panel != "ordinary" else 0
    load = exp["force"] if panel in ("combined", "reversed") else np.zeros(3)
    if panel == "reversed" and exp["schedule"][:exp["slot"]].count(body) % 2:
        load = -load
    n = len(actors)
    x = np.zeros((n, 3))
    positions, actual, velocity, gear = [x], [x], x, x
    writes, read, evidence = [], [x], []
    for j, raw in enumerate(u):
        if j < PREP:
            step = np.broadcast_to(raw, x.shape)
        else:
            if j == PREP:
                for actor in actors:
                    actor.begin(u[:PREP], np.asarray(read)[:, 0])
            step = np.stack([actor.act(raw, holding=j >= PREP+16) for actor in actors])
            evidence.append(np.stack([actor.bias for actor in actors]))
        positions.append(positions[-1]+step)
        writes.append(step)
        y, velocity, gear = simulate_step(positions, actual[-1], velocity, gear, delay, law,
                                           load if j >= PREP else 0.)
        actual.append(y)
        read.append(np.floor(y+.5))
        if j >= PREP:
            for actor, q in zip(actors, read[-1], strict=True):
                actor.receive(q)
    for actor in actors:
        actor.end()
    writes, read = np.stack(writes), np.stack(read)
    validate(writes, read, u, law, delay, load)
    # Evaluator-only target, computed after the actors finish.
    target = study.plant(law, u, delay, np.zeros(3))
    if not load.any():
        np.testing.assert_array_equal(read[:, 0], target)
    meta = {k: v for k, v in exp.items() if k not in ("u", "force")}
    return dict(**meta, delay=delay, load=load, prefix=u[:PREP], u=writes[PREP:],
                q=read[PREP:], actual=np.array(actual)[PREP:], target=target[PREP:],
                opening=evidence[0])


def run():
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import response_library_sim as sim, desk_transfer_score as source
    earlier = ROOT/"results.json.gz"
    first = json.loads(gzip.decompress(earlier.read_bytes()))
    pins = first["pins"]
    for path, expected in pins.items():
        if path != source.SOURCE and sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(path)
    for path in (ROOT/"ACTION.md", ROOT/"BRAKE.md", ROOT/"summary.json", earlier, Path(__file__),
                 Path(control.__file__), Path(body_practice_speed.__file__),
                 Path(relative_inverse.__file__)):
        pins[str(path.resolve().relative_to(Path.cwd()))] = sha256(path.read_bytes()).hexdigest()
    expected = "b91658fe6cdf3f92f46a28e4674d9ac9314078825d8a7a70cc946f6ed42f57f3"
    if pins[str(ROOT/"ACTION.md")] != expected:
        raise ValueError("Missing action protocol")
    old = json.loads(gzip.decompress(source.ARCHIVE.read_bytes()))
    models = learner.prior(old["models"]["broad"])
    past = {np.asarray(v["u"], float).tobytes() for v in first["panels"]["ordinary"]}
    overlaps = 0
    sets = {k: [] for k in PANELS}
    with patch.object(study, "SEED", 1867002):
        for exp in study.plan(sim, old):
            if exp["slot"] == 0:
                actors = {k: [control.Compensator(models, r) for r in control.ROLES] for k in sets}
            overlaps += int(exp["u"].tobytes() in past)
            for k, group in actors.items():
                sets[k].append(play(exp, k, group))
            if exp["slot"] == 5:
                print(exp["group"]+1, round(study.process_time(), 1), flush=True)
    return dict(pins=pins, roles=control.ROLES, overlaps=overlaps, panels=sets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    study.check("play.json.gz", run(), args.record, compressed=True)


if __name__ == "__main__":
    main()
