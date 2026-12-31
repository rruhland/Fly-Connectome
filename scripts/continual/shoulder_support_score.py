"""CL1948. Reproduce paired observations, held trajectory fits and contrasts."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import shoulder_support as study

ROOT = study.ROOT
TRACES = ROOT/"results.json.gz"
REPORT = ROOT/"summary.json"


def check(path, raw, record, compressed=False):
    if record:
        with path.open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=5, mtime=0) if compressed else raw)
    saved = gzip.decompress(path.read_bytes()) if compressed else path.read_bytes()
    if saved != raw:
        raise ValueError(path)


def encode(data, pretty=False):
    return (json.dumps(data, allow_nan=False, default=lambda x: x.tolist(),
                       indent=2 if pretty else None)+"\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    files = [__file__, study.__file__, study.old.__file__, study.old.desk.__file__,
             study.old.BASE, ROOT/"PROTOCOL.md"]
    paths = [Path(f).resolve().relative_to(Path.cwd()) for f in files]
    check(ROOT/"sources.sha256", "".join(
        f"{sha256(p.read_bytes()).hexdigest()}  {p}\n" for p in sorted(paths)).encode(), record)
    results, summary = study.run()
    check(TRACES, encode(results), record, True)
    check(REPORT, encode(summary, True), record)
    print("CPU", process_time())


if __name__ == "__main__":
    main()
