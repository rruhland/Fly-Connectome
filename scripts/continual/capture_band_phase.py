"""CL1697. Partition encoder offsets exactly at count transitions."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from .capture_band_score import ROOT, arm


def widths(y, q):
    """Length in counts of phase intervals matching either or both excursions."""
    if y.shape != (5, 2) or q.shape != (5, 2):
        raise ValueError("Expect two five-read windows")
    z = y+.5
    transitions = .5-np.mod(y, 1.)
    edges = np.unique(np.r_[-.5, transitions.ravel(), .5])
    mids = (edges[1:]+edges[:-1])/2
    p = np.floor(z[None]+mids[:, None, None])
    steps = np.diff(p, axis=1)
    hit = ((steps[:, 1] <= -2) & (steps[:, 2] >= 2)
           & (abs(p[:, 2]-p[:, 0]-(q[2]-q[0])) <= 2)
           & (abs(p[:, 4]-p[:, 2]-(q[4]-q[2])) <= 1))
    first, second = np.diff(edges) @ hit
    both = np.diff(edges) @ hit.all(axis=1)
    return dict(first=first, second=second, same=both, independent=first*second,
                steps=np.diff(y, axis=0).T)


def main():
    start = process_time()
    a, b = ROOT/"results.json.gz", ROOT/"transfer.json.gz"
    paths = [a, b, ROOT/"PHASE.md", Path(__file__), Path(arm.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    primary, transfer = [json.loads(gzip.decompress(p.read_bytes())) for p in (a, b)]
    assert transfer["pins"][str(a)] == pins[str(a)]
    assert pins["scripts/continual/capture_band.py"] == transfer["pins"]["scripts/continual/capture_band.py"]
    cases = primary["rows"][:2]
    u = np.stack([np.asarray(r["u"])[:11, 0] for r in cases], axis=1)
    q = np.stack([r["q"][6:11] for r in cases], axis=1)
    result = dict(pins=pins, models={})
    for mode, study in transfer["models"].items():
        p = np.array([item["p"] for item in study["cohort"]])
        y = arm.simulate(u, p, mode)
        np.testing.assert_allclose(y[:, 0], np.asarray(study["y"])[:11, :2])
        p[:, arm.NAMES.index("restitution")] = 0.
        removed = arm.simulate(u, p, mode)
        result["models"][mode] = [dict(index=item["index"], original=widths(y[6:, i], q),
                                        erase=widths(removed[6:, i], q),
                                        read4=y[4, i], measured4=[r["q"][4] for r in cases])
                                  for i, item in enumerate(study["cohort"])]
    result["cpu"] = process_time()-start
    with (ROOT/"phase.json.gz").open("xb") as f:
        content = json.dumps(result, default=lambda x:x.tolist(), allow_nan=False).encode()
        f.write(gzip.compress(content, mtime=0))
    print(result["cpu"])


if __name__ == "__main__":
    main()
