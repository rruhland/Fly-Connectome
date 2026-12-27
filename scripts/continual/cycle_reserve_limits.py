"""CL1798 follow-up. A necessary speed condition under the rapid-turn metric."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.optimize import linprog

from . import cycle_reserve as study, cycle_reserve_model as model

ROOT = study.ROOT


def quiet_ceiling(f, n):
    """At most seven steps and no rapid turns implies only one active step sign per axis."""
    if n not in (6, 7) or f.shape[1] != 3*n:
        raise ValueError("Use a three-axis, six or seven read cycle")
    # Each column contains the integrated steps for one vertex.
    vertices = np.cumsum(np.ones((n, n))-n*np.eye(n), axis=0)
    total = np.zeros(len(f))
    for axis in np.split(f, 3, axis=1):
        assert abs(axis.sum(axis=1)).max() < 1.e-11
        total += abs(axis @ vertices).max(axis=1)
    return total


def layers(m):
    best = {}
    for tilt in (False, True):
        scores = []
        for j, mask in enumerate(m.windows):
            t = m.pitch[mask] if tilt else np.empty((0, 3*m.n))
            a = np.vstack([m.a, t, -t])
            b = np.r_[m.b, np.ones(2*len(t))]
            result = linprog(-m.f[j], A_ub=a, b_ub=b, A_eq=m.mean, b_eq=np.zeros(3),
                             bounds=m.box, method="highs")
            if not result.success:
                raise ArithmeticError(result.message)
            assert (a@result.x-b).max() < 1.e-6 and abs(m.mean@result.x).max() < 1.e-6
            scores.append(-result.fun)
        name = "tilt" if tilt else "mean"
        best[name] = max(scores)
        best[name+"_interior"] = max(scores[1:-2])
    return best


def main():
    source = ROOT/"results.json.gz"
    data = json.loads(gzip.decompress(source.read_bytes()))
    files = {ROOT/"FOLLOWUP.md", source, Path(__file__)}
    for path, expected in data["pins"].items():
        assert sha256(Path(path).read_bytes()).hexdigest() == expected
    index = {r["seed"]: r for r in data["setups"]}
    records = []
    for panel in (1787, 1765):
        for old, item in study.panel(panel, files):
            seed = item["seed"]
            if seed not in index:
                continue
            p = np.array(old["film"]["params"])
            for x in index[seed]["curves"]:
                n = x["period"]
                need = model.demand(n, "lively")["need"]
                m = model.Model(p, n)
                v = dict(seed=seed, panel=panel, period=n, need=need, point=x["point"])
                if n <= 7:
                    ceiling = quiet_ceiling(m.f, n).reshape(n, -1)
                    np.testing.assert_allclose(ceiling, np.tile(ceiling[0], (n, 1)), atol=1.e-10)
                    v["quiet"] = ceiling.max()
                else:
                    v.update(layers(m))
                    v["slope"] = x["slope"]["lively"]["speed"]
                    assert v["slope"] <= v["tilt_interior"]+1.e-7
                    assert v["tilt"] <= v["mean"]+1.e-7 <= v["point"]+2.e-7
                records.append(v)
    totals = {}
    for panel in (1787, 1765):
        cohort = [r for r in records if r["panel"] == panel]
        totals[panel] = {}
        for key in ("quiet", "point", "mean", "mean_interior", "tilt", "tilt_interior", "slope"):
            subset = [r for r in cohort if (r["period"] <= 7) == (key == "quiet")]
            peak = max(subset, key=lambda r: r[key]/r["need"])
            passing = sorted({r["seed"] for r in subset if r[key] >= r["need"]})
            totals[panel][key] = dict(n=len(passing), passing=passing, peak=peak[key]/peak["need"],
                                      seed=peak["seed"], period=peak["period"])
    pins = {str(path.relative_to(Path.cwd()) if path.is_absolute() else path): sha256(path.read_bytes()).hexdigest()
            for path in files if str(path) not in data["pins"]}
    payload = dict(rows=records, totals=totals, pins=pins, cpu=process_time())
    print(totals)
    with (ROOT/"limits.json").open("x") as handle:
        json.dump(payload, handle, allow_nan=False, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
