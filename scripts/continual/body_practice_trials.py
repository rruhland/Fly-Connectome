"""CL1854 development harness. The legacy simulator is imported only at execution."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_practice as motor
from . import body_tracking as old

ROOT = Path("artifacts/cl1854_body_practice")
ARCHIVE = Path("artifacts/cl1851_body_tracking/results.json.gz")
PREVIOUS = "artifacts/cl1849_response_library/results.json.gz"
ROLES = ("raw", "cl1851", *motor.ROLES)
SCHEDULES = ("AABBAABA", "AAABABBA", "AABAABAA", "AAAABBBA")
SOURCES = ROOT / "sources.json"


def read(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def pin():
    pins = read(ARCHIVE)["pins"]
    for f in (ARCHIVE, ROOT / "PROTOCOL.md", "scripts/continual/ready_credit.py",
              "scripts/continual/table_observer.py", motor.__file__, __file__):
        key = Path(f).resolve().relative_to(Path.cwd()).as_posix()
        pins[key] = digest(f)
    with SOURCES.open("x") as f:
        json.dump(pins, f, indent=2, sort_keys=True)
        f.write("\n")


def verify():
    pins = json.loads(SOURCES.read_text())
    for key, value in pins.items():
        if digest(key) != value:
            raise ValueError(f"Changed source {key}")
    return pins


class Probe:
    """Log two-read hold predictions. Never feed scoring information back."""

    def __init__(self, actor):
        self.actor = actor

    def reset(self, prepared):
        self.actor.reset(prepared)
        self.forecasts = []

    def act(self, q, request):
        a = self.actor
        step = a.act(q, request)
        if len(self.forecasts) < 5:
            if isinstance(a, old.Tracker):
                response = a.goal if a.role == "bare" else a.response()
                x = a.model.x
                pred = ((response * x).sum(1) + (response[:, 1:] * x[:, :-1]).sum(1))
            else:
                pred = a.forecast()
            self.forecasts.append(pred)
        return step

    def end(self, q):
        self.actor.end(q)


def players(models, goal):
    actors = [old.Tracker(models["broad"], goal, role) for role in ("bare", "full")]
    for role in motor.ROLES:
        key = {"generic": "random", "narrow": "narrow"}.get(role, "broad")
        actors.append(motor.Controller(models[key], goal, role))
    return [Probe(a) for a in actors]


def mixed_bodies(sim, rng, h):
    # Keep one axis in its original speed class. All law parameters change.
    pair = {}
    for i, key in enumerate("AB"):
        fast, slow = sim.hidden(rng, 0), sim.hidden(rng, 1)
        mask = np.roll([i, 1-i, (h//3) % 2], h % 3).astype(bool)
        pair[key] = {k: np.where(mask, slow[k], fast[k]) for k in slow}
    return pair


def validate_old(old_row, row):
    for k in ("h", "j", "key", "prep"):
        assert row[k] == old_row[k]
    for k in ("request", "target"):
        np.testing.assert_array_equal(row[k], old_row[k])
    for k in ("u", "q", "actual"):
        np.testing.assert_array_equal(row[k][:, :2], np.array(old_row[k])[:, :2])


def run(study, inputs, mixed):
    sim = study.sim
    models, preparations, held, historical = inputs
    goal = models["narrow"].mean(0)
    rng = np.random.default_rng(1854000 if mixed else 1851000)
    rows = []
    for h in range(24):
        actors = players(models, goal)
        if mixed:
            schedule = SCHEDULES[h % 4]
            pair = mixed_bodies(sim, rng, h)
        else:
            schedule = "AABBAA"
            pair = {"A": sim.hidden(rng, h % 2), "B": sim.hidden(rng, 1-h % 2)}
        indices = iter(rng.choice(len(held), len(schedule)//2, replace=False))
        for j, body in enumerate(schedule):
            i = int(rng.integers(len(preparations)))
            table = (j + h//4) % 2 == 0 if mixed else j in (0, 3, 4)
            key, cmd = held[next(indices)] if table else ("other", sim.random_path(rng))
            prep = preparations[i]
            d = study.play(actors, pair[body], cmd, prep, goal)
            # The historic simulator verifies limits and independently replays
            # all receipts. Only the old motor may continue past brake read 1.
            assert not d["u"][17:, 2:].any()
            row = dict(h=h, j=j, key=key, prep=i, peak=np.max(abs(prep.cumsum(0))),
                       schedule=schedule, prior=actors[2].actor.weight,
                       predictions=np.stack([a.forecasts for a in actors], axis=1),
                       **{k: d[k] for k in ("u", "q", "actual", "request", "target")})
            if not mixed:
                validate_old(historical[len(rows)], row)
            rows.append(row)
        if (h + 1) % 6 == 0:
            print("mixed" if mixed else "reused", h+1, "histories", round(process_time(), 2),
                  flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", action="store_true", help="Record sources before testing")
    parser.add_argument("--output", type=Path, default=ROOT / "results.json.gz")
    args = parser.parse_args()
    if args.pin:
        pin()
        return
    pins = verify()
    if args.output.exists():
        raise FileExistsError(args.output)
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import body_tracking_score as study
    files = []
    preparations = [study.measured(study.action.read("varied", i, files))[0] for i in range(24)]
    assert all(str(f) in pins for f in [*files, study.LIB, study.sim.table.DONOR])
    source = read(PREVIOUS)
    held = study.sim.requests()[1]
    assert [k for k, _ in held] == source["held"]
    models = {k: np.array(v) for k, v in source["models"].items()}
    inputs = models, preparations, held, read(ARCHIVE)["rows"]
    panels = {k: run(study, inputs, k == "mixed") for k in ("reused", "mixed")}
    verify()
    study.prior.write(args.output, dict(roles=ROLES, sources=digest(SOURCES), panels=panels))
    print("CPU seconds", round(process_time(), 2), flush=True)


if __name__ == "__main__":
    main()
