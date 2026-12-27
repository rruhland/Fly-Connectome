"""CL1867 matched public command inputs and a separate offline plant."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import body_surprise as learner, response_library as lib
from .relative_inverse import bounded

ROOT = Path("artifacts/cl1867_body_surprise")
SOURCE = Path("artifacts/cl1860_desk_transfer/results.json.gz")
SEED = 1867001
PANELS = ("ordinary", "delayed", "loaded", "combined", "reversed")
PREP = 8


def conditions(models):
    broad = models["broad"]
    full = learner.prior(broad)
    return dict(full=learner.Memory(full),
                plain=learner.Memory(learner.prior(broad, onset=False)),
                ordinary=learner.Memory(learner.prior(broad, delayed=False)),
                generic=learner.Memory(learner.prior(models["random"])),
                narrow=learner.Memory(learner.prior(models["narrow"])),
                reset=learner.Memory(full, "reset"),
                latest=learner.Memory(full, "latest"),
                pooled=learner.Memory(full, "pooled"),
                erase=learner.Memory(full),
                carry=lib.Library(broad), recursive=lib.Recursive(broad))


def rollout(actor, u, q, start, details=False):
    """Active forecasts never receive the outcome until the prediction is saved."""
    actor.begin()
    predictions, freeze, shifted, prob = [], [], [], []
    for i, issued in enumerate(u):
        p = actor.predict(issued, active=i >= start)
        if i >= start:
            predictions.append(p)
            if details:
                frozen, wrong = actor.controls()
                freeze.append(frozen)
                shifted.append(wrong)
                prob.append(learner.weights(actor.log_mass))
        actor.observe(q[i+1]-q[i])
    selection = actor.finish()
    out = dict(p=np.asarray(predictions))
    if details:
        out.update(frozen=np.asarray(freeze), shifted=np.asarray(shifted),
                   memory=dict(keys=actor.keys, selected=selection, probability=prob,
                               opening=actor.opening, final=learner.weights(actor.log_mass)))
    return out


def original(actor, u, q, start):
    actor.start()
    predictions = [actor.step(q[i], command) for i, command in enumerate(u)]
    actor.step(q[-1])
    return np.stack(predictions[start:])


class Series:
    def __init__(self, models):
        self.actors = conditions(models)
        self.last = None

    def run(self, u, q, start):
        result, memory = {}, None
        if q.shape != (len(u)+1, 3) or not 0 <= start <= len(u)-6:
            raise ValueError("Expected at least six bracketed active commands")
        for key, actor in self.actors.items():
            if key in ("carry", "recursive"):
                result[key] = original(actor, u, q, start)
            elif key == "erase":
                result[key] = rollout(actor, u[start:], q[start:], 0)["p"]
            else:
                d = rollout(actor, u, q, start, key == "full")
                if key == "full":
                    memory = d["memory"]
                    result.update(full=d["p"], frozen=d["frozen"], shifted=d["shifted"])
                else:
                    result[key] = d["p"]
        previous = np.diff(q, axis=0, prepend=q[:1])[start:-1]
        result["speed"] = np.stack([previous, 2.*previous], axis=1)
        result["zero"] = np.zeros_like(result["speed"])
        repeat = np.zeros_like(previous)
        if self.last is not None:
            n = min(len(repeat), len(self.last))
            repeat[:n] = self.last[:n]
        following = np.vstack([repeat[1:], np.zeros(3)])
        result["copy"] = np.stack([repeat, repeat+following], axis=1)
        self.last = np.diff(q[start:], axis=0)
        return result, memory


def grade(u, q, start, predictions, memory):
    """Report all predicted changes on Desk, first six on the simulator."""
    if not start:
        record = predictions
    else:
        record = {k: a[:6] for k, a in predictions.items()}
    metrics = {}
    for h in (1, 2):
        target = q[start+h:] - q[start:-h]
        err = np.abs(np.stack([x[:len(target), h-1] for x in predictions.values()])-target)
        metrics[str(h)] = dict(first=err[:, 0].mean(-1), early=err[:, :5].mean((1, 2)),
                               by_joint=err[:, :5].mean(1), full=err.mean((1, 2)),
                               steps=err[:, :6].mean(-1))
        if start:
            metrics[str(h)].update(active=err[:, :16].mean((1, 2)), hold=err[:, 16:].mean((1, 2)))
    return dict(u=u, q=q, start=start, predictions=record, memory=memory, metrics=metrics)


def desk(tapes, models, old):
    series = Series(models)
    free = json.loads(gzip.decompress(SOURCE.read_bytes()))["histories"]["desk"][0]
    rows = []
    for i, (t, row, earlier) in enumerate(zip(tapes, free, old["desk"]["rows"], strict=True)):
        np.testing.assert_array_equal(t.u, row["u"])
        np.testing.assert_array_equal(t.q, row["q"])
        p, m = series.run(t.u, t.q, 0)
        for k, role in (("carry", "return"), ("recursive", "recursive")):
            expected = np.asarray(earlier["p"])[:, old["roles"].index(role)]
            np.testing.assert_allclose(p[k], expected, atol=1.e-10)
        p["free"] = np.array(row["predictions"]["free"])
        rows.append(dict(id=i+41, **grade(t.u, t.q, 0, p, m)))
    return rows


def commands(prefix, active):
    """Bound the ordinary preparation and active motion on one uninterrupted clock."""
    pre = np.diff(np.rint(prefix[:PREP].cumsum(0)*.5), axis=0, prepend=np.zeros((1, 3)))
    raw = np.vstack([pre, active])
    command = []
    position, origin, last = np.zeros((3, 3))
    for i, request in enumerate(raw):
        if i == PREP:
            origin = position.copy()
            position.fill(0.)
        last = bounded(request, position, last, origin, 4)
        position += last
        command.append(last)
    u = np.stack(command)
    assert np.max(abs(u.cumsum(0))) <= 34 and np.max(abs(u[PREP:].cumsum(0))) <= 34
    assert np.max(abs(u)) <= 8 and np.max(abs(np.diff(u, axis=0, prepend=0.))) <= 4
    assert not u[PREP+17:].any()
    return u


def plant(law, u, delay, load):
    """CL1849 held integrator. Load changes equilibrium while the state continues."""
    target = np.vstack([np.zeros(3), np.cumsum(u, axis=0)])
    q, v, g = np.zeros((3, 3))
    readings = [q.copy()]
    for i in range(1, len(target)):
        j = np.maximum(0, i-law["lag"]-delay)
        delayed = target[j, np.arange(3)]*law["gain"]
        g = np.clip(g, delayed-law["slack"], delayed+law["slack"])
        equilibrium = g+load if i > PREP else g
        for _ in range(8):
            v += (law["omega"]**2*(equilibrium-q)-2*law["decay"]*law["omega"]*v)/8.
            v = np.clip(v, -law["speed"], law["speed"])
            q += v/8.
        readings.append(np.floor(q+.5))
    return np.stack(readings)


def systems(sim, rng, h):
    pair = {}
    for k, name in enumerate("AB"):
        fast = sim.hidden(rng, False)
        slow = sim.hidden(rng, True)
        mask = np.roll([k, 1-k, (h//3) % 2], h % 3).astype(bool)
        law = {a: np.where(mask, slow[a], fast[a]) for a in fast}
        load = rng.choice([-1., 1.], 3)*rng.uniform(2., 6., 3)
        pair[name] = (law, load)
    return pair


def plan(sim, old):
    rng = np.random.default_rng(SEED)
    _, held = sim.requests()
    assert [k for k, _ in held] == old["held"]
    for h in range(24):
        schedule = ("AABBAA", "AAABBA")[(h//2) % 2]
        pair = systems(sim, rng, h)
        indices = iter(rng.choice(len(held), 9, replace=False))
        for j, name in enumerate(schedule):
            preceding, prefix = held[next(indices)]
            key, active = held[next(indices)] if (h+j) % 2 == 0 else ("other", sim.random_path(rng))
            u = commands(prefix, active)
            law, load = pair[name]
            yield dict(group=h, slot=j, schedule=schedule, body=name, key=key,
                       preceding=preceding, u=u, law=law, force=load)


def simulate(sim, exp, panel, series):
    law, u = exp["law"], exp["u"]
    body = exp["body"]
    delay = 2 if body == "B" and panel in ("delayed", "combined", "reversed") else 0
    load = exp["force"] if panel in ("loaded", "combined", "reversed") else np.zeros(3)
    if panel == "reversed" and exp["schedule"][:exp["slot"]].count(body) % 2:
        load = -load
    q = plant(law, u, delay, load)
    if not delay and not load.any():
        np.testing.assert_array_equal(q, sim.test_motion(law, u))
    p, m = series.run(u, q, PREP)
    meta = {k: v for k, v in exp.items() if k not in ("u", "force")}
    return dict(**meta, load=load, delay=delay, **grade(u, q, PREP, p, m))


def run():
    from . import table_observer  # noqa: F401  legacy import ordering
    from . import response_library_sim as sim, desk_transfer_score as source
    from . import relative_inverse as motor
    files = [Path(__file__), Path(learner.__file__), Path(motor.__file__), Path(lib.__file__),
             Path(source.__file__), Path(source.fit.__file__), SOURCE, ROOT/"PROTOCOL.md",
             Path(table_observer.__file__), sim.table.DONOR, Path(sim.table.__file__),
             Path(sim.table.windows.__file__)]
    tapes, _, old, pins, _ = source.inputs()
    for p in files:
        pins[str(p.resolve().relative_to(Path.cwd()))] = sha256(p.read_bytes()).hexdigest()
    if pins[str(SOURCE)] != "bbfd40975d2d04faac4e05744891a7c2ca8d7d00f9115cd6af3fe5008b8858a3":
        raise ValueError("CL1860 observations changed")
    if pins[str(ROOT/"PROTOCOL.md")] != "40ae97f5eb39689c4a7081826dd3ffdffc02abc035c2891b7b3cc413c208c8fc":
        raise ValueError("Missing original protocol")
    models = {k: np.array(v) for k, v in old["models"].items()}
    result = dict(pins=pins, desk=desk(tapes, models, old), panels={k: [] for k in PANELS})
    for exp in plan(sim, old):
        if exp["slot"] == 0:
            actors = {k: Series(models) for k in PANELS}
        for panel, actor in actors.items():
            result["panels"][panel].append(simulate(sim, exp, panel, actor))
        if exp["slot"] == 5:
            print(exp["group"]+1, round(process_time(), 1), flush=True)
    return result


def encode(data, indent=None):
    return json.dumps(data, allow_nan=False, default=lambda x: x.tolist(), indent=indent).encode()+b"\n"


def check(name, data, record, compressed=False):
    path = ROOT/name
    raw = encode(data, indent=None if compressed else 2)
    if record:
        with path.open("xb") as out:
            out.write(gzip.compress(raw, compresslevel=6, mtime=0) if compressed else raw)
    else:
        saved = gzip.decompress(path.read_bytes()) if compressed else path.read_bytes()
        if raw != saved:
            raise ValueError(f"Mismatch in {name}")
    print(name, "CPU", process_time(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    check("results.json.gz", run(), args.record, compressed=True)


if __name__ == "__main__":
    main()
