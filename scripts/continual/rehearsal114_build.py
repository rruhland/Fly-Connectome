"""Make and verify the isolated CL2114 rehearsal from pinned numeric evidence."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

from . import rehearsal114 as core

ROOT = Path("artifacts/cl2114_rehearsal")
SOURCE = Path("artifacts/cl2111_reversal")
PRIOR = Path("artifacts/cl2085_ready_transfer/ready-transfer.pyz")
ACQUIRED = Path("artifacts/cl2107_rebound_practice/acquired.npz")
CLOCK = Path("artifacts/cl2092_ready_clock")
EXAMPLES = [Path("artifacts/cl1952_field_receipts/example")/f"{i:03}.json" for i in (1, 2, 3)]
APP = "rehearsal.pyz"
reader, TICK = core.reader, core.TICK


def settings():
    import numpy as np
    assert sha256(PRIOR.read_bytes()).hexdigest() == "06ee032139d6f683c13e6721c5107db851db1f6da7be925563ac56a9ab3c1e89"
    with ZipFile(PRIOR) as z:
        model = json.loads(z.read("settings.json"))
    with np.load(ACQUIRED, allow_pickle=False) as src:
        model["face"] = src["w"].tolist()
    return {k: model[k] for k in ("prior", "gains", "steer", "rate", "face")}


def load(src):
    with gzip.open(src) as f:
        return json.load(f)["groups"]


def convert(row, *, complete=False):
    """Wrap CL2111 observations/actual references. Supply synthetic Ready bookkeeping.

    Full witness includes all post-expiry observations on the unchanged target.
    The bundled rehearsal ends with terminal feedback at optical expiry.
    """
    log, command = row["log"], row["command"]
    home, blade = log[0][2:4]
    assert len(log) == len(command) == 60 and blade is not None
    d = dict(version=3, synthetic=True, active=None, start=-1., home=home, limits=[[-4., 4.]]*5,
             drive=dict(joints=list(reader.JOINTS)), center=[0.]*3, samples=[], marks=[], exchanges=[],
             table_processing=[], survey=dict(profile="desk1", blade=blade),
             onset=dict(profile="pause2", wrist=[]), terminal_feedback=None,
             wrist_relay=dict(profile="react1", holds=[], resumed=[], uses=[], bridges=[]))
    previous = [0]*5
    for i, (now, q, ref, face, frames, active, ended, reason) in enumerate(log):
        assert face == blade
        assert list(core.counts(ref, home)) == previous
        for f in frames:
            stamp = f["stamp"]
            d["samples"].append(dict(sampled=now, stamp=stamp, point=None))
            d["marks"].append([f[k] for k in ("face", "ball", "wrist")])
            d["table_processing"].append([stamp, f["processed"], True])
            pair = [f["wrist_stamp"], f["wrist_processed"]]
            d["onset"]["wrist"].append(None if f["wrist"] is None else pair)
        if ended and not complete:
            assert reason == "expired" and d["active"] is not None
            d["terminal_feedback"] = dict(sampled=now, q=q, ref=ref)
            break
        first = active and d["active"] is None
        if first:
            d["active"] = now
        delta = [a-b for a, b in zip(command[i], previous, strict=True)]
        previous = command[i]
        target = [a+b*TICK for a, b in zip(ref, delta, strict=True)]
        if i+1 < len(log):
            assert target == log[i+1][2]
        wrote = first or any(delta)
        line = dict(start=now, sampled=now, sensed=now, chosen=now, before_write=now,
                    ack=now+.007602, q=q+[0.], ref=ref+[0.], issued=target+[0.],
                    late=False, wrote=wrote, request=[x*TICK/reader.STRIDE for x in delta])
        if d["active"] is not None:
            line.update(output_caps_raw=[0]*6, retained=not wrote)
        d["exchanges"].append(line)
    d["summary"] = dict(demo=False, role="pan", cycles=len(d["exchanges"]),
                        captures=len(d["samples"]), detected_release=d["active"] is not None,
                        end="Optical stream expired" if d["terminal_feedback"] else "Time limit")
    return d


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()


def archive():
    from io import BytesIO
    from zipfile import ZipInfo, ZIP_DEFLATED
    model = settings()
    # Keep only observations and receipt data for the two histories.
    paired = [convert(r) for r in load(SOURCE/"mjpg-0.json.gz")["carry"]]
    earlier = [r["record"] for r in load(CLOCK/"mjpg-0.json.gz")["ready"]]
    with gzip.open(SOURCE/"hands.json.gz") as f:
        rows = json.load(f)["rows"]
    negative, = [r["log"] for r in rows if (r["height"], r["scene"], r["j"]) == (160, "fast", 1)]
    demos = dict(histories=dict(acquired=paired, earlier=earlier), negative=negative)
    files = {"__main__.py": b"from edge.rehearsal114_cli import main\nraise SystemExit(main())\n",
             "settings.json": encode(model), "demo.json": encode(demos)}
    with ZipFile(PRIOR) as z:
        for name in z.namelist():
            if name.startswith("edge/") and name not in (
                    "edge/ready_transfer85_cli.py", "edge/ready_transfer85_queue.py"):
                files[name] = z.read(name)
    for stem in ("face_lesson96", "reversal111", "ready_clock92", "ready_clock92_cli",
                 "rehearsal114", "rehearsal114_cli"):
        files["edge/"+stem+".py"] = Path(__file__).with_name(stem+".py").read_bytes()
    files["manifest.json"] = encode({k: sha256(v).hexdigest() for k, v in files.items()})
    stream = BytesIO()
    with ZipFile(stream, "w") as z:
        for name, payload in sorted(files.items()):
            assert len(payload) <= 4*1024**2
            z.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
    return stream.getvalue()


def isolated(program):
    from tempfile import TemporaryDirectory
    import subprocess
    import sys
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/APP).write_bytes(program)
        for src in EXAMPLES:
            (path/src.name).write_bytes(src.read_bytes())
        names = [src.name for src in EXAMPLES]

        def run(*args):
            cmd = [sys.executable, "-I", "-S", "-B", APP, *args, "--json"]
            return json.loads(subprocess.check_output(cmd, cwd=path))

        demo, review = run("demo"), run("review", *names)
        local = review["histories"]["local"]["offers"]
        assert local[:2] == run("review", *names[:2])["histories"]["local"]["offers"]
        assert [o["curve_reads"] for o in local] == [1, 2, 2]
        assert local[-1]["after"] == local[-1]["before"]
        assert demo["closed_fingers"]["read"] > 1
        for data in (demo, review):
            for h in data["histories"].values():
                for row in h["offers"]:
                    assert len(row.pop("decisions")) == row["reads"]
        assert {p.name for p in path.iterdir()} == {APP, *names}
        return demo, review


def verify_or_record(name, data, record):
    dst = ROOT/name
    if record and not dst.exists():
        with dst.open("xb") as f:
            f.write(data)
    assert data == dst.read_bytes(), name


def main():
    import argparse
    from time import process_time
    import resource
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Assertions required")
    start = process_time()
    program = archive()
    demo, review = isolated(program)
    verify_or_record(APP, program, args.record)
    verify_or_record("demo.json", encode(demo)+b"\n", args.record)
    verify_or_record("review.json", encode(review)+b"\n", args.record)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    print(len(program), sha256(program).hexdigest())
    print("CPU seconds", process_time()-start+children.ru_utime+children.ru_stime)


if __name__ == "__main__":
    main()
