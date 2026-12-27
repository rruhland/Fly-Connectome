"""Read fixed elapsed stopping errors from CL1854 trajectories."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .body_practice_score import ACTIVE, ROOT

MILLISECONDS = np.arange(0, 501, 100)


def timeline(rows):
    u, request, q, y, target = (np.stack([r[k] for r in rows])
                                 for k in ("u", "request", "q", "actual", "target"))
    index = ACTIVE + MILLISECONDS * 30 // 1000
    # The 16th command and last active outcome are aligned at index 16 in q.
    command = u.cumsum(1)[:, index-1]
    reference = request.sum(1)[:, None, None]
    error = abs(command - reference)
    position = abs(y[:, index] - target[:, -1, None, None])
    follow = abs(q[:, index] - target[:, index-1, None])
    remain = np.stack([abs(np.diff(y[:, k:], axis=1)).sum(1).max(-1) for k in index], axis=1)
    return dict(command=error.mean((0, 3)), position=position.mean((0, 3)),
                tracking=follow.mean((0, 3)), remaining=remain.mean(0),
                remaining_max=remain.max(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, default=ROOT/"results.json.gz")
    parser.add_argument("--followup", type=Path, default=ROOT/"speed.json.gz")
    parser.add_argument("--output", type=Path, default=ROOT/"stops.json")
    args = parser.parse_args()
    data = {"milliseconds": MILLISECONDS, "panels": {}}
    for path in (args.initial, args.followup):
        raw = path.read_bytes()
        source = json.loads(gzip.decompress(raw))
        for label, rows in source["panels"].items():
            data["panels"][label] = dict(source=sha256(raw).hexdigest(), roles=source["roles"],
                                         **timeline(rows))
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False, default=lambda a: a.tolist(), separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
