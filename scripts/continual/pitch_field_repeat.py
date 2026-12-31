"""Post-hoc control for repeating an identical opening. Reuses CL2031 traces."""
import argparse
import gzip
import json
from time import process_time

import numpy as np

from . import pitch_field_timing as timing, pitch_field_report as report


def prefix(r):
    u = np.array(r["command"][:r["end"]])[:, 1:4]
    a = np.flatnonzero((np.diff(u, axis=0, prepend=0.) > 0.).any(axis=1))[0]
    return u[a:a+timing.N].tolist()


def inspect(body, kernel):
    online = report.read(body)[0]["static_online"]
    groups = dict(same=[], changed=[])
    for i in range(16):
        eligible = [r for r in online[i::16] if r["active"]]
        first = eligible[0]
        fit = timing.window(first, kernel)
        y0 = fit[-1]
        theta = timing.estimate(*fit)
        for r in eligible[1:]:
            x, d, y = timing.window(r, kernel)
            selection = "same" if prefix(first) == prefix(r) else "changed"
            groups[selection].append([float(np.abs(k-y).mean()) for k in (x, x+d*theta, y0)])
    return {k: dict(n=len(rows), mean=np.mean(rows, axis=0).tolist() if rows else None)
            for k, rows in groups.items()}


def main():
    start = process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    kernel = np.array(json.loads(gzip.decompress(timing.PRIOR.read_bytes()))["kernels"]["same"][:2])
    data = {body: inspect(body, kernel) for body in report.BODIES}
    encoded = json.dumps(data, allow_nan=False, indent=2, sort_keys=True).encode()
    path = report.ROOT / "repeat.json"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(encoded)
    assert path.read_bytes() == encoded
    print(data, round(process_time()-start, 3))


if __name__ == "__main__":
    main()
