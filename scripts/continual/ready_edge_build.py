"""CL2018. Developer-only reconstruction of archived public CL1992 simulations."""
import argparse
from dataclasses import asdict
import gzip
import inspect
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from . import edge_return_live as live, edge_return_panels as setup, ready_kit_build as kit
from . import field_session, field_receipts as reader, ready_kit_motor as rates
from . import ready_edge as motor, ready_edge_memory as evidence
from . import ready_edge_replay as review, ready_edge_cli as cli

ROOT = Path("artifacts/cl2018_ready_edge")
APP = "ready-edge.pyz"
SAVED = live.ROOT/"steady.json.gz"
MODES = ("sense", "side")
EXAMPLES = [kit.EXAMPLES/f"{j:03}.json" for j in (1, 2, 3)]


def model():
    prior = live.prior.player("curve")
    return dict(prior=prior.prior.tolist(), gains=prior.gains.tolist(),
                steer=live.coefficients("sense")[0].tolist())


def trial(world, j, mode, original):
    p, seed = world.p[j], world.seeds[j]
    scene, shifted = world.scenes[j], world.shifted[j]
    steer, cues = live.coefficients(mode)
    empty = live.render.empty(p, seed, scene, shifted)
    agent = live.active.Session(original.weights(), steer, original.estimate().values(),
                                cues=cues, empty=empty)
    agent.vision = live.replay.Optics("paired")
    view = live.Camera(live.replay.view(seed, scene, shifted, "paired"), agent)
    result, rows, _ = live.s.run(p, agent, view, details=True)
    del result["decision_ms"]
    live.replay.verify(result)
    return result, rows, agent


def compare(row, result, rows, agent, original, target, errors):
    """Check simulation against archive, then each scalar calculation independently."""
    assert json.loads(kit.app.canonical(result)) == {k: target[k] for k in result}
    assert asdict(agent.orientation) == target["orientation"]
    assert original.save() == target["before"]
    assert original.weights().tolist() == target["weights"]
    guard = live.guard.Trace()
    for step, actual, expected in zip(row.attempt.steps, row.proposals["carry"], rows, strict=True):
        obs, proposal, receipt = expected
        o, r = step.observation, step.receipt
        assert o.frames == obs.frames and o.blade == obs.blade and o.time == obs.time
        assert o.q == obs.q and o.ref == obs.ref
        assert r.issued == receipt.issued and r.ack == receipt.ack and r.wrote == receipt.wrote
        assert actual == proposal, (o.time, actual, proposal)
        guard.observe(*expected)
    review.verify_match(row)
    value = guard.reading()
    assert json.loads(kit.app.canonical(live.records.bank.pack(value))) == target["reading"]
    original.update(value)
    assert original.save() == target["after"]

    def error(label, a, b):
        a, b = np.asarray(a), np.asarray(b)
        assert a.shape == b.shape
        difference = float(np.max(np.abs(a-b)))
        assert difference < 1.e-8, (label, difference)
        errors[label] = max(errors.get(label, 0.), difference)

    scalar = row.next_memory
    assert scalar.count == original.count
    a, b, c = scalar.matrix
    error("information", [[a,b], [b,c]], original.information)
    error("rhs", scalar.rhs, original.rhs)
    error("body", scalar.body, original.body)
    error("estimate", scalar.estimate(), original.estimate().values())
    error("weights", row.player.weights, target["weights"])
    error("max_shift", row.player.max_shift, target["max_shift"])
    arcs, lag = row.trace.evidence()
    assert bool(arcs) == (value is not None)
    if value:
        error("turns", [*arcs, *((0.,)*6,)*(3-len(arcs))], value.arcs)
        assert (lag is not None) == (value.lag is not None)
        if lag is not None:
            error("lag", lag, value.lag)


def generate(saved):
    import cv2
    cv2.setNumThreads(1)
    settings = model()
    demo, grades, errors, histories = [], [], {}, []
    for i in range(20):
        world = setup.steady(i)
        assert json.loads(kit.app.canonical(live.prior.old.meta(world))) == saved["worlds"][i]
        for mode in MODES:
            original, memory = live.prior.player("curve"), evidence.Curve()
            totals = dict(mode=mode, group=world.group, shifted=world.shifted[0], reads=0, offers=0,
                          enabled=0, waits=0, updates=0, power=0)
            tapes, scores = [], []
            for j, target in enumerate(saved["games"][mode][i]):
                result, rows, agent = trial(world, j, mode, original)
                record = json.loads(kit.record(rows))
                angle = agent.orientation.tilt if mode == "sense" and agent.orientation.present else None
                row = review.replay(record, settings, memory, idle_tilt=angle, controls=False)
                compare(row, result, rows, agent, original, target, errors)
                memory = row.next_memory
                totals["reads"] += len(rows)
                totals["offers"] += 1
                totals["enabled"] += sum(p.enabled for p in row.proposals["carry"])
                totals["waits"] += int(not result["active"])
                totals["power"] += result["power"]
                totals["updates"] = memory.count
                if i < 2:
                    tapes.append(dict(tilt=angle, record=record))
                    scores.append(dict(power=result["power"], strict=result["strict"]))
            histories.append(totals)
            if i < 2:
                demo.append(tapes)
                grades.append(dict(mode=mode, group=world.group, scores=scores))
        print("Verified", i+1, world.group, flush=True)
    return settings, demo, grades, dict(errors=errors, histories=histories)


def source():
    assert kit.digest((ROOT/"PROTOCOL.md").read_bytes()) == "d7aa4c47c4f470cecdbb68168aff30b57ac92e87163af6a65b8881dcfe7429db"
    assert kit.digest(SAVED.read_bytes()) == "efe4797e2ec12a3c93890cf56b59da7861a4980bffcd6ac1e72fade5ffa7230f"
    data = json.loads(gzip.decompress(SAVED.read_bytes()))
    for path, checksum in data["pins"].items():
        assert kit.digest(Path(path).read_bytes()) == checksum, path
    return data


def archive(settings, demo, grades):
    """Fixed modules and JSON only. Leave simulation, NumPy and image code out."""
    def extract(imports, *objects):
        return (imports+"\n\n"+"\n".join(map(inspect.getsource, objects))).encode()

    files = {
        "__main__.py": b"from edge.ready_edge_cli import main\nraise SystemExit(main())\n",
        "edge/__init__.py": b"",
        "edge/field_session.py": extract("from dataclasses import dataclass", field_session.Cue,
                                         field_session.Proposal, field_session.Screen),
        "edge/edge_return_session.py": extract(
            "from math import isfinite\nfrom . import field_session as base", motor.Screen),
        "edge/release_optics.py": extract(
            "from math import sqrt\nfrom . import field_vision as fv", motor._paired),
        "edge/ready_kit_motor.py": extract("from math import tau\nTICK = tau/4096", rates.counts),
        "settings.json": kit.app.canonical(settings),
        "demo.json": kit.app.canonical(demo),
        "grades.json": kit.app.canonical(grades),
    }
    for module in (reader, motor.field_vision, motor, evidence, review, cli):
        path = Path(module.__file__)
        files["edge/"+path.name] = path.read_bytes()
    assert set(files) == cli.FILES-{"manifest.json"}
    return kit.make_archive(files)


def isolated(payload):
    with TemporaryDirectory() as folder:
        home = Path(folder)
        (home/APP).write_bytes(payload)

        def call(*args):
            command = [sys.executable, "-I", "-S", "-B", APP, *args, "--json"]
            return json.loads(subprocess.check_output(command, cwd=home))

        demo = call("demo")
        assert {f.name for f in home.iterdir()} == {APP}
        names = [p.name for p in EXAMPLES]
        for source in EXAMPLES:
            (home/source.name).write_bytes(source.read_bytes())
        copies = call("review", *names)
        assert [r["prior_updates"] for r in copies["offers"]] == [0, 1, 2]
        assert [r["learned"] for r in copies["offers"]] == [True, True, False]
        assert copies["offers"][1]["first_difference"]
        assert call("review", *names[:2])["offers"] == copies["offers"][:2]
        assert {f.name for f in home.iterdir()} == {APP, *names}
        return demo, copies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Create only missing generated files")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled")
    start = process_time()
    settings, tapes, grades, checks = generate(source())
    payload = archive(settings, tapes, grades)
    demo, copies = isolated(payload)
    for history, expected in zip(demo["histories"], checks["histories"][:4], strict=True):
        assert history["updates"] == expected["updates"]
        assert sum(x["simulation"]["power"] for x in history["offers"]) == expected["power"]
    fields = ("offers", "reads", "enabled", "waits", "updates", "power")
    totals = {mode: {k: sum(r[k] for r in checks["histories"] if r["mode"] == mode)
                     for k in fields} for mode in MODES}
    assert all(row["reads"] == 7200 for row in totals.values())
    checks.update(by_mode=totals, action_mismatches=0, engagement_mismatches=0)
    paths = [ROOT/"PROTOCOL.md", SAVED, *EXAMPLES, Path(__file__)]
    paths.extend(Path(m.__file__) for m in (kit, kit.app, reader, field_session, rates,
                                            motor.field_vision, motor, evidence, review, cli))
    pins = {str(p.resolve().relative_to(Path.cwd())): kit.digest(p.read_bytes()) for p in paths}
    for name, content in ((APP, payload), ("demo.json", kit.app.canonical(demo)+b"\n"),
                          ("review.json", kit.app.canonical(copies)+b"\n")):
        kit.write(ROOT/name, content, args.record)
        pins[str(ROOT/name)] = kit.digest(content)
    summary = dict(pins=pins, archive_bytes=len(payload), reissue=checks,
                   synthetic_review=copies, simulation_demo=demo["source"])
    kit.write(ROOT/"summary.json", (json.dumps(summary, indent=2, sort_keys=True)+"\n").encode(),
              args.record)
    print(totals, checks["errors"], len(payload), "parent CPU seconds", round(process_time()-start, 2))


if __name__ == "__main__":
    main()
