"""CL1818. Separate jerk into common pitch and other movements on equal windows."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from . import cycle_reserve_analysis as analysis

ROOT = analysis.ROOT
COLUMNS = ("pan", "shoulder", "elbow", "wrist", "roll", "common_pitch", "all")


def split(x, switch):
    """Assign each third difference to its final read. First position precedes onset."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 5 or len(x) < 4 or not np.all(np.isfinite(x)):
        raise ValueError("Need at least four five-axis positions")
    d = np.diff(x, n=3, axis=0)
    common = d[:, 1:4].sum(axis=1)**2/3
    energy = np.c_[d*d, common, np.sum(d*d, axis=1)]
    assert np.all(common <= energy[:, 1:4].sum(axis=1)+1.e-12)
    bins = np.digitize(np.arange(len(d))+2-switch, [8, 16])
    out = np.zeros((3, len(COLUMNS)))
    np.add.at(out, bins, energy)
    return out


def compare(rows, alternative, channel, files):
    """Ordinary and phase-only both use the shortest stop of all eight actors."""
    paired = []
    for i, (row, follow) in enumerate(zip(rows, alternative, strict=True)):
        assert row["seed"] == follow["seed"]
        slots = row["slots"]
        phase = follow.get("slot", slots["average"])
        first = analysis.first_write(phase, slots["average"])
        assert first == follow["first"]
        j = row["switch"]
        if j is None:
            assert phase["issued"] == slots["ordinary"]["issued"]
            continue
        onset = slots["ordinary"]["onset"]
        assert onset == phase["onset"] and j == phase["switch"]
        stop = min(phase["stop"], *(s["stop"] for s in slots.values()))
        record = dict(seed=row["seed"], switch=onset+j, stop=stop)
        for role, source in (("ordinary", "prior"), ("phase", "governed" if follow["changed"] else "average")):
            f = ROOT/f"{source}-{i}.json.gz"
            files.add(f)
            trace, = analysis.load(f)
            assert trace["seed"] == row["seed"]
            x = np.array([r[channel] for r in trace["trace"][16:]])[onset-1:stop+1]
            if channel == "issued":
                expected = np.array((phase if role == "phase" else slots["ordinary"])["issued"])
                np.testing.assert_array_equal(x, expected[onset-1:stop+1]*analysis.STEP)
            record[role] = split(x, j)
        paired.append(record)
    total = {k:sum(row[k] for row in paired) for k in ("ordinary", "phase")}
    delta = total["phase"] - total["ordinary"]
    assert abs(delta.sum(axis=0)[-1] - delta[:, :5].sum()) < 1.e-9
    return dict(rows=paired, **total, delta=delta, by_axis=delta.sum(axis=0))


def compute():
    x, y = (ROOT/name for name in ("play.json.gz", "governed.json.gz"))
    files = {x, y, Path(__file__), Path(analysis.__file__)}
    rows = [r for r in analysis.load(x)["rows"] if r["level"]]
    alternative = analysis.load(y)["rows"]
    results = {k:compare(rows, alternative, k, files) for k in ("issued", "measured")}
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
    return dict(columns=COLUMNS, bins=["through 7", "8 to 15", "16 onward"], pins=pins, **results)


if __name__ == "__main__":
    result = compute()
    with (ROOT/"jerk.json").open("x") as f:
        json.dump(dict(result, cpu=time.process_time()), f, allow_nan=False, default=lambda x:x.tolist())
        f.write("\n")
    for k in ("issued", "measured"):
        print(k, result[k]["by_axis"], result[k]["delta"][:, -1])
