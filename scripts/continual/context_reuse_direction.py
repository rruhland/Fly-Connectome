"""CL1820. Evaluator-only comparison of limit timing and command direction."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from .context_reuse import STEP

ROOT = Path("artifacts/cl1820_context_reuse")


def inspect(row, marks):
    """Negative pitch reserve at first eligible contact, then direction at second."""
    trace = row["trace"]
    times = np.array([t["obs"]["now"] for t in trace])
    assert np.all(np.diff(times) > 0)
    u, q = (np.array([t[k][1:4] for t in trace])/STEP for k in ("issued", "measured"))
    origin = np.array(row["prefix"]["origin"][1:4])/STEP
    a, b = [int(np.searchsorted(times, c["time"], side="left"))-1 for c in row["contacts"][1:3]]
    assert 0 < a < b < len(times)
    assert all(trace[j]["started"] and not trace[j]["stopped"] for j in range(a, b+1))
    np.testing.assert_array_equal(u[[a, b]], [m["command"] for m in marks[1:3]])
    down = 34.+np.minimum(u, u-origin)
    up = 34.-np.maximum(u, u-origin)
    assert down.min() >= 0 and up.min() >= 0
    assert min(down[a].min(), up[a].min()) == marks[1]["reserve"]
    # Use the first lower-bound observation since activation for timing.
    begin = next(j for j, t in enumerate(trace) if t["started"])
    ids = np.flatnonzero(down[begin:b+1, 2] == 0)+begin
    first_limit = float(1000.*times[ids[0]]-marks[1]["time"]) if len(ids) else None
    return dict(lower=down[a], upper=up[a], minimum=down[a:b+1].min(0),
                issued=u[b]-u[b-1], measured=q[b]-q[b-1], speed=marks[2]["speed"],
                before=marks[1]["time"]-times[a]*1000., after=marks[2]["time"]-times[b]*1000.,
                limit_from_first_ms=first_limit)


def summarize(items):
    def take(key):
        return np.array([r[key] for r in items])
    lower, upper, minimum = map(take, ("lower", "upper", "minimum"))
    values = {}
    for k in ("issued", "measured"):
        x = take(k)
        values[k] = dict(positive=(x > 0).sum(0), zero=(x == 0).sum(0), mean=x.mean(0))
    stamps = [r["limit_from_first_ms"] for r in items if r["limit_from_first_ms"] is not None]
    return dict(n=len(items), lower=lower.mean(0), upper_nearer=(upper.min(1) < lower.min(1)).sum(),
                at_first=(lower == 0).sum(0), reached=(minimum == 0).sum(0),
                speed=take("speed").mean(), limit_n=len(stamps),
                limit_ms=np.median(stamps) if stamps else None, **values)


def compare(rows):
    return dict(reset=summarize([r["reset"] for r in rows]),
                carry=summarize([r["carry"] for r in rows]),
                wrist_decreased=sum(int(r["carry"]["lower"][2] < r["reset"]["lower"][2]) for r in rows))


def main():
    start = process_time()
    source = ROOT/"motion.json.gz"
    files = [source, Path(__file__), Path(__file__).with_name("context_reuse.py")]
    motion = json.loads(gzip.decompress(source.read_bytes()))
    cases = []
    stats = {}
    for name in ("original", "varied"):
        rows = []
        for i, entry in enumerate(motion[name]["rows"]):
            if not entry["selected"] or min(map(len, entry["marks"])) < 3:
                continue
            data = dict(seed=entry["seed"], panel=name)
            for j, role in enumerate(("reset", "carry")):
                kind = ("reset", "always")[j]
                folder = ROOT/f"{name}-{kind}-{i//24}"
                if name == "original" and role == "reset":
                    folder = ROOT.parent/"cl1813_repeat_land"/str(i//24)
                path = folder/f"active-{i%24}.json.gz"
                files.append(path)
                buf = path.read_bytes()
                assert motion["pins"][str(path)] == sha256(buf).hexdigest()
                row, = json.loads(gzip.decompress(buf))
                assert row["seed"] == data["seed"]
                data[role] = inspect(row, entry["marks"][j])
            rows.append(data)
        stats[name] = compare(rows)
        cases.extend(rows)
    stats["all"] = compare(cases)
    pins = {str(f.resolve().relative_to(Path.cwd())):sha256(f.read_bytes()).hexdigest() for f in set(files)}
    out = dict(stats=stats, rows=cases, pins=pins, cpu=process_time()-start)
    with (ROOT/"direction.json").open("x") as f:
        json.dump(out, f, default=lambda v:v.tolist(), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
