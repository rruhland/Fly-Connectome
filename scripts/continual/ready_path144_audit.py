"""Compare the browser parser with Python using public synthetic records only."""
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_CHILDREN
import subprocess
from time import process_time

from . import field_receipts as reader, motion_school122 as motion
from . import ready_transfer85 as original, ready_transfer85_cli as archive

ROOT = Path("artifacts/cl2144_ready_path")
SCRIPT = Path(__file__).with_name("ready_path144.js")
FIXTURES = Path("artifacts/cl1952_field_receipts/example")
MODEL = Path("artifacts/cl2085_ready_transfer/ready-transfer.pyz")

# The parser is evaluated in an isolated context with no DOM or I/O globals.
NODE = r"""
const fs = require("node:fs"), vm = require("node:vm");
const sandbox = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), sandbox);
const batches = JSON.parse(fs.readFileSync(0, "utf8"));
const out = batches.map(input => {
  try {
    return sandbox.readyPath144.review(input);
  } catch (e) {
    return {error: String(e.message)};
  }
});
process.stdout.write(JSON.stringify(out));
"""


def browser(batches):
    return json.loads(subprocess.check_output(
        ["node", "-e", NODE, str(SCRIPT)], input=json.dumps(batches).encode()))


def reference(records, model):
    session = original.Session(model)
    offers, paths = [], []
    interrupted = inactive = 0
    for i, doc in enumerate(records, 1):
        attempt = reader.parse(doc)
        assert session.consume(doc).attempt == attempt
        path = motion.observations(attempt)
        count = len(path.issued) if path else 0
        if path:
            paths.append(asdict(path))
        interrupted += not attempt.complete
        inactive += doc["active"] is None
        offers.append(dict(index=i, eligible=path is not None, intervals=count,
                           reason=next(iter(attempt.reasons), None)))
    report = dict(paths=paths, files=len(records), eligible=len(paths),
                  skipped=len(records)-len(paths), interrupted=interrupted,
                  inactive=inactive, offers=offers, intervals=sum(len(p["issued"]) for p in paths),
                  synthetic=session.synthetic)
    return json.loads(json.dumps(report))


def load_panel():
    for height in ("ordinary", "higher"):
        for i in range(8):
            with gzip.open(f"artifacts/cl2132_clock_power/{height}-{i}.json.gz") as src:
                data = json.load(src)
            for trial in data["trials"]:
                row = trial["paths"][trial["roles"]["carry"]["index"]]
                yield row["record"]


def samples():
    return [FIXTURES/f"{j:03d}.json" for j in (1, 2, 3)]


def save(name, doc):
    path = ROOT/name
    payload = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+"\n"
    if path.exists():
        previous = json.loads(path.read_bytes())
        if "cpu" in doc:
            previous["cpu"] = doc["cpu"]
        assert previous == json.loads(payload)
    else:
        with path.open("x") as f:
            f.write(payload)


def cpu():
    other = getrusage(RUSAGE_CHILDREN)
    return process_time() + other.ru_utime + other.ru_stime


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    t = cpu()
    model = archive.contents(MODEL)[0]
    example = reference([reader.load(p) for p in samples()], model)
    assert browser([[p.read_text() for p in samples()]]) == [example]
    save("example-paths.json", example)
    # Each synthetic offer has its own time origin. Never join these sessions.
    trials = list(load_panel())
    expected = [reference([d], model) for d in trials]
    actual = browser([[json.dumps(d)] for d in trials])
    assert len(actual) == len(expected) == 128
    for i, (candidate, ref) in enumerate(zip(actual, expected, strict=True)):
        assert candidate == ref, i
    results = {"files": len(actual), "matching": len(expected)}
    for tag in ("eligible", "skipped", "interrupted", "inactive", "intervals"):
        results[tag] = sum(entry[tag] for entry in actual)
    results.update(sha256=sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest(),
                   cpu=cpu()-t)
    save("audit.json", results)
    print(results)


if __name__ == "__main__":
    main()
