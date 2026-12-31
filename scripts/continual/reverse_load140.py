"""CL2140. A read-only recovery demand diagnostic on relative target counts."""
from __future__ import annotations

from collections import deque
import csv
import gzip
from hashlib import sha256
import json
from math import tau
from pathlib import Path
import subprocess
from time import process_time

ROOT = Path("artifacts/cl2140_reverse_load")
PRIOR = Path("artifacts/cl2132_clock_power")
PIN = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv"
HASH = "51d398bea6233bae466690045d460c6696e69ab07e6838a22b85e893bf622720"
AXES = ("shoulder", "elbow", "wrist")
CARRY = {8: "trained_old", 12: "trained_middle", 16: "carry"}
HEIGHTS = ("ordinary", "higher")


def save(path, doc):
    """Idempotent replay with a separate local CPU counter."""
    payload = json.dumps(doc, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        old = json.loads(path.read_text())
        old["cpu"] = doc["cpu"]
        assert old == json.loads(payload), path
    else:
        with path.open("x") as f:
            f.write(payload)


def recovery(receipts, window=.101):
    """Yield demand for each (seconds, integer pitch targets), starting neutral.

    Include the reference already in effect at the lower bound, also when no
    receipt falls near that boundary. Clearing the deque on a hold would erase
    a sustained displacement. No measured or simulator state is required.
    """
    pending = deque()
    last = (0, 0, 0)
    for t, u in receipts:
        if not (0 <= t < 3600 and 0 < window <= 1 and len(u) == 3 and
                all(abs(x) < 1024 and x == int(x) for x in u) and
                (not pending or pending[-1][0] < t)):
            raise ValueError("invalid relative receipt")
        pending.append((t, last))
        while pending[0][0] < t - window - 1.e-12:
            pending.popleft()
        yield t, [max(0, int(v - min(r[i] for _, r in pending))) for i, v in enumerate(u)]
        last = tuple(u)


def maxima(values):
    return [max(a) for a in zip([0, 0, 0], *values, strict=True)]


def desk():
    content = subprocess.check_output(["git", "show", PIN])
    if sha256(content).hexdigest() != HASH:
        raise ValueError("unexpected Desk 65 observations")
    samples = {i: [] for i in range(41, 59)}
    for r in csv.DictReader(content.decode().splitlines()):
        ack = sum(float(r[k + "_ms"]) for k in ("read", "sense", "choose", "convert", "ack"))
        cmd = tuple(round(float(r["cmd_" + k + "_deg"]) * 4096 / 360) for k in AXES)
        samples[int(r["id"])].append((ack * .001, cmd))
    a = {k: list(recovery(rows)) for k, rows in samples.items()}
    peak = {k: maxima(u for _, u in vals) for k, vals in a.items()}
    early = maxima(p for k, p in peak.items() if k < 51)
    late = maxima(p for k, p in peak.items() if k >= 51)
    misses = {k: [round(t * 1000, 3) for t, u in vals if outside(u, early)]
              for k, vals in a.items() if k >= 51}
    return dict(physical_sha256=HASH, rows=sum(map(len, samples.values())), early=early, later=late,
                bounds=maxima([early, late]), peaks=peak, later_excess_ms=misses)


def outside(d, limit):
    return any(x > b for x, b in zip(d, limit, strict=True))


def exchanges(row):
    if not row["active"]:
        return
    doc = row["record"]
    for step in doc["exchanges"]:
        if step["wrote"] or step.get("retained"):
            goal = tuple(round((step["issued"][i] - doc["home"][i]) * 4096 / tau)
                         for i in (1, 2, 3))
            yield step["ack"], goal


def exposure(row, bounds):
    events = [(t, d) for t, d in recovery(exchanges(row), .100) if t <= row["until"]]
    start = next((t for t, d in events if outside(d, bounds)), None)
    return dict(peak=maxima(d for t, d in events), onset_s=start, power=row["power"],
                exposed=[int(start is not None and start < hit[0]) for hit in row["impacts"][1:]])


def panel(rows, bounds):
    stats = [exposure(row, bounds) for row in rows]
    return dict(peak=maxima(s["peak"] for s in stats), n=len(stats),
                outside=sum(s["onset_s"] is not None for s in stats),
                powered=[[sum(s["exposed"][k - 1] for s in stats if s["power"] >= k),
                          sum(s["power"] >= k for s in stats)] for k in (1, 2, 3, 4, 8)])


def history(height, i):
    with gzip.open(PRIOR / f"{height}-{i}.json.gz") as src:
        return json.load(src)["trials"]


def original(trial, rate):
    return trial["paths"][trial["roles"][CARRY[rate]]["index"]]


def pilot():
    t = process_time()
    evidence = desk()
    groups = {}
    for height in HEIGHTS:
        trials = [a for i in range(8) for a in history(height, i)]
        for rate in CARRY:
            groups[f"{height}_{rate}"] = panel([original(a, rate) for a in trials], evidence["bounds"])
    result = dict(desk=evidence, groups=groups, cpu=process_time()-t)
    save(ROOT / "pilot.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    pilot()
