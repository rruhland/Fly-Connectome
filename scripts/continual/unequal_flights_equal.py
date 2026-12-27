"""CL1706. Independently check equal-flight thresholds using launch variables."""
from hashlib import sha256
import json
from pathlib import Path
import gzip
from time import process_time

import numpy as np

from .unequal_flights_margin import ROOT, motion, cycle


def equal_case(p, chosen):
    from scipy.optimize import linprog
    from scipy import sparse
    total, k, i, j = np.asarray(chosen["case"][:4], int)
    n, m = chosen["case"][4:6]
    assert abs(n-m) < 1.e-9
    speed, omega = motion.matrix(p, total)
    center = np.stack([speed[0, i], speed[k, j]])
    bonus = .05*omega[[i, j]]
    d = np.eye(total)-np.roll(np.eye(total), 1, axis=0)
    steps = np.kron(np.eye(4), d)
    a = sparse.csr_matrix(np.vstack([steps, -steps, steps@steps, -steps@steps]))
    b = np.repeat([8, 8, 4, 4], 4*total)
    lo = np.maximum(-34-p[111:115], -34).repeat(total)
    hi = np.minimum(34-p[111:115], 34).repeat(total)
    t = np.array([n, m])/30
    eq = np.r_[np.zeros(4*total), t, 0.]
    limits = list(zip(lo, hi))+[(np.sqrt(2*9.81*.045), 9.81*dt) for dt in t]+[(None,None)]

    def solve(e):
        joint = np.column_stack([-(1+e)*center, [[1., e], [e, 1.]], np.full(2, 1+e)])
        lhs = sparse.vstack([sparse.hstack([a, sparse.csr_matrix((len(b), 3))]), joint])
        rhs = np.r_[b, (1+e)*bonus+e*9.81*t[::-1]]
        fit = linprog(np.r_[np.zeros(4*total+2), -1.], A_ub=lhs, b_ub=rhs,
                      A_eq=eq[None], b_eq=[9.81*t@t/2], bounds=limits, method="highs")
        assert fit.success and np.max(lhs@fit.x-rhs) < 1.e-7
        return fit.x

    floor, ceiling = chosen["necessary"], 1.
    success = solve(ceiling)
    assert success[-1] > 1.e-7
    for _ in range(17):
        mid = (floor+ceiling)/2
        trial = solve(mid)
        if trial[-1] > 1.e-7:
            success, ceiling = trial, mid
        else:
            floor = mid
    return dict(period=n, feasible=ceiling, margin=success[-1], launch=success[-3:-1],
                command=success[:-3].reshape(4, total), bonus=bonus, center=center@success[:-3])


def main():
    start = process_time()
    archive = ROOT/"margins.json.gz"
    paths = [Path(__file__), ROOT/"EQUAL.md", archive, Path(motion.__file__), cycle.PREFIX]
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in paths}
    bodies = {r["seed"]:np.array(r["params"]) for r in json.loads(cycle.PREFIX.read_bytes())["rows"]
              if r["offer"] == 0}
    cases = []
    for r in json.loads(gzip.decompress(archive.read_bytes()))["cases"]:
        selection = r["groups"]["equal"]
        result = equal_case(bodies[r["seed"]], selection)
        reduction = result["feasible"]-r["groups"]["all"]["necessary"]
        cases.append(dict(seed=r["seed"], bound=reduction, selection=selection, **result))
        print(r["seed"], result["feasible"], reduction)
    data = dict(pins=pins, cases=cases, cpu=process_time()-start)
    with (ROOT/"equal.json").open("x") as f:
        json.dump(data, f, default=lambda x:x.tolist(), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
