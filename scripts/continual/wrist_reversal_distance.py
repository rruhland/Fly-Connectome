"""CL1828. Check the timing comparison after exact matching of command path too."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

from . import wrist_reversal_results as report


def summary(rows, delay):
    roles = ("old", f"shift{delay}", f"wait{delay}")
    common = [r for r in rows if report.matching(r, delay)]
    equal = [r for r in common if len({r["motion"][k]["path"] for k in roles}) == 1]
    assert all(r["release"] is not None for r in equal)
    data = {}
    for role in roles:
        x = [r["motion"][role] for r in equal]
        ref = [r["motion"]["old"] for r in equal]
        y = [r["contacts"][1] for r in x]
        z = [r["contacts"][1] for r in ref]
        data[role] = dict(first=sum(r["n"] >= 1 for r in x), second=sum(r["n"] >= 2 for r in x),
                          speed=sum(a[0] > b[0] for a, b in zip(y, z, strict=True)),
                          rise=sum(a[1] > b[1] for a, b in zip(y, z, strict=True)),
                          fast=sum(a[0] > .05 for a in y), enough=sum(a[1] >= .045 for a in y),
                          peak=max(a[1] for a in y)*1000)
    return dict(common=len(common), equal=[r["seed"] for r in equal],
                contacts=report.contact(equal, roles), stats=data)


def main():
    start = process_time()
    data = json.loads(gzip.decompress(report.SOURCE.read_bytes()))
    paths = [report.SOURCE, Path(__file__), Path(report.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    stats = {str(d):summary(data["rows"], d) for d in (2, 4)}
    with (report.ROOT/"distance.json").open("x") as f:
        json.dump(dict(stats=stats, pins=pins, cpu=process_time()-start), f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
