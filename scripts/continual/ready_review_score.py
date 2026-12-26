"""CL1611. Package and test a local copy of the offline Ready review."""
from collections import Counter
from io import BytesIO
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

from . import ready_receipts_score as base, ready_review as review

ROOT = Path("artifacts/cl1611_ready_review")
ARCHIVE = ROOT/"ready-review.zip"
PROTOCOL = "0c59a49995c7b6f2737e844a7740010bfd1a9eb1c1266696fc9d600877f44e79"
SHIFT = 30*86400.
HOME = (.12, -.495, -.44, .88, -.65)


def transport(data):
    """Construct a native-shaped fixture. Joint offsets and device times are invented."""
    def six(v):
        return [q+b for q,b in zip(v, HOME, strict=True)]+[.4]

    out = dict(data, home=list(HOME), limits=[[u+x,v+x] for (u,v), x in zip(data["limits"], HOME, strict=True)],
               active=None if data["active"] is None else data["active"]+SHIFT,
               samples=[], exchanges=[], table_processing=[], onset=dict(wrist=[]))
    for sample, timing in zip(data["samples"], data["onset"]["wrist"], strict=True):
        stamp, read = sample["stamp"]+SHIFT, sample["sampled"]+SHIFT
        out["samples"].append(dict(sample, stamp=stamp, sampled=read))
        out["table_processing"].append([stamp, (stamp+read)/2, True])
        out["onset"]["wrist"].append(None if timing is None else [timing[0]+SHIFT, (timing[1]+SHIFT+read)/2])
    for e in data["exchanges"]:
        now = e["sampled"]+SHIFT
        out["exchanges"].append(dict(sampled=now, start=now-.011, before_write=now+.001,
                                    ack=now+.008, late=False, ref=six(e["ref"]),
                                    q=six(e["q"]), issued=six(e["issued"])))
    return out


def example(data, i):
    record = transport(data)
    if i < 2:
        record = base.with_terminal(record)
        sample = record["samples"][-1]
        record["table_processing"].append([sample["stamp"], sample["sampled"], True])
    else:
        record["summary"] = dict(record["summary"], end="Timing discontinuity", interval_fault={})
    return record


def compare(raw, a, b, counts):
    plain = base.convert(raw)
    moved = transport(plain)
    for name in ("updating", "frozen"):
        original, x = getattr(a, name).replay(plain)
        shifted, y = getattr(b, name).replay(moved)
        if name == "updating":
            counts["waits"] += int(original["lesson"] == "inactive")
            counts["active"] += int(original["lesson"] != "inactive")
        counts[name+"_cuts"] += int(original.get("cut") != shifted.get("cut"))
        counts[name+"_missing"] += len({v["i"] for v in x} ^ {v["i"] for v in y})
        counts[name+"_proposals"] += len(x)
        changes = sum(u["delta"] != v["delta"] for u,v in zip(x, y, strict=True))
        counts[name+"_different"] += changes
        assert original["lesson"] == shifted["lesson"]
        if name == "updating":
            decisions = shifted["comparisons"]
        else:
            fixed = shifted["comparisons"]
            assert [v["i"] for v in decisions] == [v["i"] for v in fixed]
            changed = sum(u["delta"] != v["delta"] for u,v in zip(decisions, fixed, strict=True))
            counts["compared"] += len(fixed)
            counts["changed"] += changed
            counts["drops_changed"] += int(changed > 0)
            counts["first_changes"] += changed if not raw["offer"] else 0
            if shifted.get("reason"):
                rows = [e for e in moved["exchanges"] if e["sampled"] >= moved["active"]]
                peak = review.after_cut(rows[shifted["cut"]:])
                counts["followed"] += int(peak is not None)
                counts["moved"] += int(bool(peak))
    return plain


def assemble(examples):
    inputs = {k:p for k,p in base.package.inputs().items() if k.startswith(("artifacts/", "scripts/"))}
    for name in ("ready_receipts", "ready_review"):
        p = Path("scripts/continual")/(name+".py")
        inputs[str(p)] = p
    inputs["README.md"] = ROOT/"USAGE.md"
    files = {key:path.read_bytes() for key,path in inputs.items()}
    files.update({"scripts/__init__.py":b"", "scripts/continual/__init__.py":b"",
                  "review.py":b'from scripts.continual.ready_review import main\n\nif __name__ == "__main__":\n    main()\n'})
    for i, data in enumerate(examples):
        files[f"example/drop-{i}.json"] = (json.dumps(data, allow_nan=False)+"\n").encode()
    out = BytesIO()
    with ZipFile(out, "w") as archive:
        for key, payload in sorted(files.items()):
            member = ZipInfo("ready-review/"+key)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(member, payload, compress_type=ZIP_DEFLATED)
    return out.getvalue(), list(inputs.values())


def check(blob):
    def call(cwd, *args, bad=False):
        cmd = [sys.executable, "-B", "-E", "-s", *args]
        run = subprocess.run(cmd, cwd=cwd, capture_output=True)
        assert run.returncode == (2 if bad else 0), run.stderr
        return run.stderr if bad else run.stdout

    with TemporaryDirectory() as tmp:
        with ZipFile(BytesIO(blob)) as z:
            z.extractall(tmp)
        root = Path(tmp)/"ready-review"
        def tree():
            return {p:p.read_bytes() for p in root.rglob("*") if p.is_file()}
        snapshot = tree()
        outputs = {}
        for mode, flags in (("summary", []), ("html", ["--html"])):
            ref = call(Path.cwd(), "-m", "scripts.continual.ready_review", str(root/"example"), *flags)
            out = call(root, "review.py", "example", *flags)
            assert out == ref and b"interrupted" in out and str(root).encode() not in out
            assert out.count(b"learned") == 2
            outputs[mode] = sha256(out).hexdigest()
            if mode == "summary":
                print(out.decode())
            else:
                html = out
        assert tree() == snapshot
        invalid = root/"example/private-path.json"
        invalid.write_text("private invalid data")
        error = call(root, "review.py", "example", bad=True)
        assert b"private" not in error and b"Record 4" in error
        return outputs, html


def run():
    assert sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest() == PROTOCOL
    paths = [ROOT/"PROTOCOL.md", Path(__file__), Path("tests/test_ready_review.py"),
             base.ROOT/"results.json", Path(base.__file__)]
    public = json.loads((base.ROOT/"results.json").read_bytes())
    examples, totals = [], {}
    for panel in ("cl1420", "cl1434"):
        counts = Counter()
        for g in range(4):
            path = base.SOURCE/panel/"vision"/"local"/f"part-{g}.json.gz"
            assert sha256(path.read_bytes()).hexdigest() == public["pins"][str(path)]
            paths.append(path)
            a, b = review.Review(), review.Review()
            for raw in json.loads(gzip.decompress(path.read_bytes())):
                plain = compare(raw, a, b, counts)
                if panel == "cl1420" and g == 0 and raw["offer"] < 3:
                    examples.append(example(plain, raw["offer"]))
        totals[panel] = dict(counts)
        print(panel, totals[panel], flush=True)
    key = base.REAL+"artifacts/real_bouncing/desk65/readings.csv"
    data = subprocess.check_output(["git", "show", key])
    assert sha256(data).hexdigest() == public["pins"][key]
    readings = list(csv.DictReader(data.decode().splitlines()))
    first = {}
    for r in readings:
        if 51 <= int(r["id"]) <= 58 and float(r["read_ms"]) == 0.:
            first[r["id"]] = max(abs(float(r[f"cmd_{axis}_deg"])) for axis in ("shoulder","elbow","wrist"))
    assert len(first) == 8
    outside = sum(v-.005 > 8*360/4096 for v in first.values())
    blob, files = assemble(examples)
    checks, html = check(blob)
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files+paths}
    pins[key] = sha256(data).hexdigest()
    pins[str(ARCHIVE)] = sha256(blob).hexdigest()
    result = dict(pins=pins, panels=totals, desk_opening_deg=first, desk_outside=outside, verification=checks)
    return {ARCHIVE:blob, ROOT/"example.html":html, ROOT/"results.json":(json.dumps(result, sort_keys=True,
                                                                       indent=2, allow_nan=False)+"\n").encode()}


if __name__ == "__main__":
    for file, payload in run().items():
        if file.exists() or sys.argv[1:] == ["--verify"]:
            assert file.read_bytes() == payload
        else:
            with file.open("xb") as f:
                f.write(payload)
    print("CPU s", sum(sum(resource.getrusage(kind)[:2])
                       for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)))
