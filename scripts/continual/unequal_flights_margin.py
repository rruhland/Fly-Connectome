"""CL1706 supplement. Bound required restitution using valid speed certificates."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import unequal_flights_score as base
from .unequal_flights_score import ROOT, cycle, motion

LOCK = "371badb8c30c9a36e2dbb06a09ba02a860700f8141ec5a530a7a0edad33d7ce3"


def threshold(n, m, weight, speed):
    """Necessary restitution from a support bound independent of free height."""
    _, _, lo, hi = motion.weights(n, m)
    def at(z):
        launch, incoming, _ = motion.demands(n, m, z)
        a = weight*launch[0]+(1-weight)*launch[1]
        b = weight*incoming[0]+(1-weight)*incoming[1]
        if np.any(b+speed <= 0):
            raise ValueError("Nonpositive denominator")
        return (a-speed)/(b+speed)
    return np.minimum(at(lo), at(hi))


def paired(row, solver, speed, omega, e):
    """Relax impact locations and award both maximum angular boosts."""
    from scipy.optimize import linprog
    from scipy import sparse
    _, k, i, j = row[:4].astype(int)
    n, m = row[4:6]
    _, _, lo, hi = motion.weights(n, m)
    demand = motion.demands(n, m, 0., e)[2]
    slope = motion.demands(n, m, 1., e)[2]-demand
    center = np.stack([speed[0, i], speed[k, j]])
    bonus = .05*omega[[i, j]]
    extra = np.column_stack([-center, slope, np.ones(2)])
    a = sparse.vstack([sparse.hstack([solver.a, sparse.csr_matrix((len(solver.b), 2))]), extra])
    b = np.r_[solver.b, bonus-demand]
    bounds = list(zip(solver.lo, solver.hi))+[(lo, hi), (None, None)]
    fit = linprog(np.r_[np.zeros(center.shape[1]+1), -1.], A_ub=a, b_ub=b,
                  bounds=bounds, method="highs", options={"dual_feasibility_tolerance":1.e-10})
    if not fit.success:
        raise RuntimeError(fit.message)
    w = np.clip(-fit.ineqlin.marginals[-2], 0., 1.)
    combined = np.array([w, 1-w])
    _, certified = solver.solve((combined@center)[None])
    budget = certified[0]+combined@bonus
    low = threshold(n, m, w, budget)
    upper = budget-min(combined@(demand+slope*z) for z in (lo, hi))
    assert -1.e-7 < upper+fit.fun < 1.e-5
    return dict(e=e, weight=w, speed=budget, threshold=low, z=fit.x[-2],
                need=demand+slope*fit.x[-2], allowed=center@fit.x[:-2]+bonus,
                margin=-fit.fun, upper=upper)


def refine(p, data, limit=500):
    n, m, weight, demand, center, bonus = data[:, 4:10].T
    lower = threshold(n, m, weight, center+bonus)
    initial = lower.copy()
    open_cases = np.flatnonzero(center+bonus >= demand)
    checks, models = [], {}

    def check(idx, e):
        total = int(data[idx, 0])
        if total not in models:
            models[total] = motion.Support(p, total), *motion.matrix(p, total)
            # Initialize the common HiGHS scheduler on one thread before linprog.
            models[total][0].solve(models[total][1][0, :1])
        r = paired(data[idx], *models[total], e)
        checks.append(dict(idx=idx, **r))
        lower[idx] = max(lower[idx], r["threshold"])
        return r

    for idx in open_cases:
        check(idx, .62)
    weak = lower.copy()
    witness = None
    for _ in range(limit):
        idx = lower.argmin()
        answer = check(idx, lower[idx]+.0005)
        if answer["margin"] >= -1.e-8:
            witness = dict(idx=idx, case=data[idx], **answer)
            break

    def best(keep):
        indices = np.flatnonzero(keep)
        idx = indices[lower[indices].argmin()]
        return dict(first=initial[indices].min(), weak=weak[indices].min(),
                    necessary=lower[idx], idx=idx, case=data[idx])
    return dict(open_cases=open_cases, remaining=np.flatnonzero(weak <= .62),
                checks=checks, witness=witness,
                groups={name:best(mask) for name, mask in base.panels(data).items()})


def main():
    start = process_time()
    pins = {}
    for f in (Path(__file__), ROOT/"MARGIN.md", ROOT/"results.json", cycle.PREFIX,
              Path(base.__file__), Path(motion.__file__)):
        pins[str(f.resolve().relative_to(Path.cwd()))] = sha256(f.read_bytes()).hexdigest()
    assert pins[str(ROOT/"MARGIN.md")] == LOCK
    primary = json.loads((ROOT/"results.json").read_bytes())
    assert all(pins.get(k, v) == v for k,v in primary["pins"].items())
    cases = []
    for r in json.loads(cycle.PREFIX.read_bytes())["rows"]:
        if r["offer"] != 0:
            continue
        archive = ROOT/f'{r["seed"]}.json.gz'
        pins[str(archive)] = sha256(archive.read_bytes()).hexdigest()
        data = np.asarray(json.loads(gzip.decompress(archive.read_bytes()))["rows"])
        record = refine(np.array(r["params"]), data)
        cases.append(dict(seed=r["seed"], **record))
        print(r["seed"], len(record["checks"]), len(record["remaining"]),
              record["groups"]["all"], process_time()-start, flush=True)
    out = dict(pins=pins, cases=cases, cpu=process_time()-start)
    with (ROOT/"margins.json.gz").open("xb") as f:
        content = json.dumps(out, default=lambda x:x.tolist(), allow_nan=False).encode()
        f.write(gzip.compress(content, mtime=0))


if __name__ == "__main__":
    main()
