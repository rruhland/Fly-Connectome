"""Developer-only reproduction of the self-contained CL1972 demonstration.

Build the numeric examples from locked CL1963 public campaigns, export only
observations and receipts, and independently check scalar replay and grades.
"""
import argparse
import gzip
from hashlib import sha256
import inspect
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from . import field_context_score as source
from . import field_receipts as fr, field_session
from . import ready_kit_cli as app
from .ready_kit_replay import demonstration, replay

ROOT = Path("artifacts/cl1972_ready_kit")
KIT = ROOT/"ready-kit.pyz"
EXAMPLES = Path("artifacts/cl1952_field_receipts/example")
RESULTS = source.ROOT/"results.json.gz"
CODE = ("field_receipts", "field_vision", "ready_kit_motor", "ready_kit_replay", "ready_kit_cli")
PROTOCOL = "87a4e9f8c14d2cf07c86b94be5d789784f7af2780e792f805eb233f9948e33ad"


def digest(b):
    return sha256(b).hexdigest()


def record(rows):
    """Synthetic v3 envelope for CL1958 simulation telemetry.

    Preserve all optical stamps, pre-write values, simulated actions and
    acknowledgments. Gripper, local bounds, caps, intermediate clock stamps
    and native metadata are placeholders for a strict numeric reader.
    """
    first = rows[0][0]
    d = dict(version=3, synthetic=True, active=None, home=first.home, limits=[[-4., 4.]]*5,
             drive=dict(joints=fr.JOINTS), center=[0., 0., 0.], samples=[], marks=[],
             exchanges=[], table_processing=[], survey=dict(profile="desk1", blade=first.blade),
             onset=dict(profile="pause2", wrist=[]), terminal_feedback=None,
             wrist_relay=dict(profile="react1", holds=[], resumed=[], uses=[], bridges=[]))
    for o, p, r in rows:
        t = o.time
        for f in o.frames:
            d["samples"].append(dict(sampled=t, stamp=f.stamp, point=None))
            d["marks"].append([f.face, f.ball, f.wrist])
            d["table_processing"].append([f.stamp, f.processed, True])
            d["onset"]["wrist"].append(None if f.wrist is None else [f.wrist_stamp, f.wrist_processed])
        if p.enabled and d["active"] is None:
            d["active"] = t
        row = dict(start=t-.010, sampled=t, sensed=t+.0002, chosen=t+.001,
                   before_write=t+.002, ack=r.ack, q=(*o.q, 0.), ref=(*o.ref, 0.),
                   request=[x/fr.STRIDE for x in p.change], issued=(*r.issued, 0.),
                   wrote=r.wrote, late=False)
        if d["active"] is not None:
            row.update(retained=r.retained, output_caps_raw=[0]*6)
        d["exchanges"].append(row)
    d["summary"] = dict(demo=False, role="pan", cycles=len(rows), captures=len(d["samples"]),
                        detected_release=d["active"] is not None, end="Time limit")
    return app.canonical(d)


def code():
    files = {"__main__.py": b"from kit.ready_kit_cli import main\nraise SystemExit(main())\n",
             "kit/__init__.py": b""}
    for name in CODE:
        files[f"kit/{name}.py"] = Path(__file__).with_name(name+".py").read_bytes()
    # Only the standard-library records and screen from CL1958. The original
    # session imports NumPy, so the isolated runtime uses the scalar readout.
    types = (field_session.Cue, field_session.Proposal, field_session.Screen)
    files["kit/field_session.py"] = ("from dataclasses import dataclass\n\n"+
                                     "\n".join(map(inspect.getsource, types))).encode()
    for i in range(1, 4):
        files[f"examples/{i}.json"] = (EXAMPLES/f"{i:03}.json").read_bytes()
    return files


def make_archive(files):
    stream = BytesIO()
    manifest = app.canonical({k:digest(v) for k, v in files.items()})
    with ZipFile(stream, "w") as z:
        for name, data in sorted({**files, "manifest.json": manifest}.items()):
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def generate(saved):
    files = code()
    weights = [np.load(source.audit.MOTORS[k])["weights"].tolist() for k in app.MOTORS]
    bank = source.context.Memory(np.load(source.BANK))
    practice = np.column_stack([*bank.x, bank.utility]).astype("<f8")
    files["practice.bin"] = practice.tobytes()
    files["motor.json"] = app.canonical(dict(order=app.MOTORS, weights=weights,
                                              scale=bank.scale.tolist()))
    grades, maximum = [], 0.
    p, _ = source.world(0)
    for i, params in enumerate(p):
        grades.append([])
        for k, w in enumerate(weights):
            archived = saved["games"][0]["episodes"][i][k]
            actual, rows, _ = source.sessions.run(params, field_session.Session(w),
                                                  source.cameras(0, i), details=True)
            del actual["decision_ms"]
            assert actual == archived["row"]
            payload = record(rows)
            history = replay(json.loads(payload), w)
            for s, candidate, (o, proposal, receipt) in zip(
                    history.attempt.steps, history.proposals, rows, strict=True):
                assert s.observation.frames == o.frames and s.observation.q == o.q
                assert s.observation.ref == o.ref and s.observation.time == o.time
                assert s.receipt.issued == receipt.issued and s.receipt.ack == receipt.ack
                assert candidate == proposal
            got, expected = demonstration(history), archived["evidence"]
            if expected is None:
                assert got is None
            else:
                error = np.max(np.abs(np.asarray(got)-source.context.Evidence(**expected).values()))
                maximum = max(maximum, float(error))
            files[f"offers/{i+1:02}-{k}.json"] = payload
            grades[-1].append(dict(active=actual["active"], power=actual["power"],
                                   measured_turns_s=actual["measured"][3],
                                   measured_jerk_speed=actual["measured"][2],
                                   after_expiry_counts=actual["coast"]))
    assert maximum < 1.e-10
    files["grades.json"] = app.canonical(grades)
    return make_archive(files), maximum


def check_memory(saved, archive):
    """Probe the carry readout across all published histories. No new play."""
    kit = app.Bundle(archive)
    errors = []
    for i, game in enumerate(saved["games"]):
        memory = app.Memory()
        for rows, expected in zip(game["episodes"], saved["history"]["carry"][i], strict=True):
            k = memory.choose()
            assert k == expected["role"]
            obs = rows[k]["evidence"]
            memory = kit.bank.learn(memory, None if obs is None else obs["body"]+obs["optics"])
            assert memory.count == expected["state"]["count"]
            errors.extend(abs(x-y) for x, y in zip(memory.belief, expected["state"]["belief"]))
    assert max(errors) < 1.e-10
    return max(errors)


def isolated(payload, saved):
    with TemporaryDirectory() as folder:
        target = Path(folder)/KIT.name
        target.write_bytes(payload)
        def run(*args):
            cmd = [sys.executable, "-I", "-S", "-B", target.name, *args, "--json"]
            return json.loads(subprocess.check_output(cmd, cwd=folder))
        demo = run("demo")
        prefix = run("demo", "--through", "4", "--save", "prefix.json")
        resumed = run("demo", "--resume", "prefix.json")
        assert demo["offers"] == prefix["offers"]+resumed["offers"]
        assert demo["checkpoint"] == resumed["checkpoint"]
        for row, expected in zip(demo["offers"], saved["history"]["carry"][0], strict=True):
            assert app.MOTORS.index(row["motor"]) == expected["role"]
            assert row["cumulative_updates"] == expected["state"]["count"]
            assert row["online"]["power"] == expected["power"]
        reports = run("review", "--compare", "prefix.json")
        assert all(r["motor_updates"] == 0 for r in reports["records"])
        return demo, prefix["checkpoint"], reports


def write(path, value, create):
    if create and not path.exists():
        with path.open("xb") as f:
            f.write(value)
    assert path.read_bytes() == value, path.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Create only missing generated artifacts.")
    args = parser.parse_args()
    start = process_time()
    assert digest((ROOT/"PROTOCOL.md").read_bytes()) == PROTOCOL
    assert digest(RESULTS.read_bytes()) == "b8a35392c1178e20e86d0b99d15e080911f298c64535a2fbab0bfe3f8b85915a"
    saved = json.loads(gzip.decompress(RESULTS.read_bytes()))
    for name, expected in saved["pins"].items():
        assert digest(Path(name).read_bytes()) == expected
    payload, encoding_error = generate(saved)
    with ZipFile(BytesIO(payload)) as z:
        belief_error = check_memory(saved, z)
    demo, checkpoint, reports = isolated(payload, saved)
    checks = dict(parent=digest(RESULTS.read_bytes()), bytes=len(payload), sha256=digest(payload),
                  scalar_decisions=12*60*3, simulated_histories=24, scalar_choices=24*12,
                  maximum_belief_error=belief_error, maximum_feature_error=encoding_error,
                  isolated_restart_after=4)
    write(KIT, payload, args.record)
    write(ROOT/"after-04.json", app.canonical(checkpoint)+b"\n", args.record)
    for name, value in (("demo", demo), ("review", reports), ("checks", checks)):
        write(ROOT/(name+".json"), (json.dumps(value, indent=2)+"\n").encode(), args.record)
    print(checks, round(process_time()-start, 3), "parent CPU seconds")


if __name__ == "__main__":
    main()
