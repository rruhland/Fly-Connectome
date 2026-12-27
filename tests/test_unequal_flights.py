"""CL1706. Verify averaged demands and probe the LP bounds independently."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.continual import unequal_flights_margin as audit
from scripts.continual.unequal_flights_margin import ROOT, motion, cycle, base


def unpack(path):
    return json.loads(gzip.decompress(path.read_bytes()))


@pytest.fixture(scope="module")
def bodies():
    return {r["seed"]:np.array(r["params"]) for r in json.loads(cycle.PREFIX.read_bytes())["rows"]
            if r["offer"] == 0}


@pytest.mark.parametrize("n,m", [(5.31, 7.69), (5., 11.), (13., 13.)])
def test_impact_weights(n, m):
    e = .62
    w, limit, lo, hi = motion.weights(n, m, e)
    assert 0 <= w <= 1 and lo <= hi
    for z in np.linspace(lo, hi, 17):
        launch, incoming, need = motion.demands(n, m, z, e)
        t = np.array([n, m])/30
        np.testing.assert_allclose(launch*t-9.81*t*t/2, [z,-z], atol=1.e-12)
        np.testing.assert_allclose(9.81*t-launch, incoming[::-1], atol=1.e-12)
        assert np.all(launch >= np.sqrt(2*9.81*.045)-1.e-9)
        assert np.all(incoming >= -1.e-9)
        np.testing.assert_allclose(e*incoming+(1+e)*need, launch)
        actual = np.dot([w, 1-w], need)
        assert actual >= limit-1.e-10
        if n >= e*m:
            assert actual == pytest.approx(limit)
    assert audit.threshold(n, m, w, limit) == pytest.approx(e)


def test_grid_covers_even_and_odd_periods():
    # Generate using both original impact orders and count only sorted durations.
    possible, rejected = 0, 0
    for total in range(8, 37):
        for k in range(1, total):
            n = k+motion.END[None, :]-motion.END[:, None]
            m = total-n
            valid = (n >= 4.-1.e-9) & (m <= 18.+1.e-9) & (n <= m+1.e-9)
            possible += int(valid.sum())
            # Flight-height condition with free relative height.
            rejected += int((valid & (9.81*(n*n+m*m)/60 < np.sqrt(2*9.81*.045)*total)).sum())
    assert possible == 48056 and rejected == 1369
    np.testing.assert_allclose(base.BLEND.sum(axis=1), 1.)
    assert base.BLEND.min() >= 0.


def reference(p, period):
    from scipy import sparse
    d = np.eye(period)-np.roll(np.eye(period), 1, axis=0)
    steps = np.kron(np.eye(4), d)
    a = sparse.csr_matrix(np.vstack([steps, -steps, steps@steps, -steps@steps]))
    b = np.repeat([8, 8, 4, 4], 4*period)
    lo = np.maximum(-34-p[111:115], -34).repeat(period)
    hi = np.minimum(34-p[111:115], 34).repeat(period)
    return a, b, list(zip(lo, hi))


def test_saved_direct_and_interpolated_objectives(bodies):
    from scipy.optimize import linprog
    seed = 151919
    p = bodies[seed]
    table = np.asarray(unpack(ROOT/f"{seed}.json.gz")["rows"])
    for direct in [0, 1]:
        for row in table[table[:, -1] == direct][::max(1,int((table[:, -1] == direct).sum())//5)]:
            period, k, i, j = row[:4].astype(int)
            matrix = motion.matrix(p, period)[0]
            np.testing.assert_allclose(matrix[0], motion.patch.center(p, period), atol=1.e-12)
            c = row[6]*matrix[0, i]+(1-row[6])*matrix[k,j]
            a, b, limits = reference(p, period)
            ans = linprog(-c, A_ub=a, b_ub=b, bounds=limits,
                          options={"dual_feasibility_tolerance":1.e-10})
            assert ans.success and -ans.fun <= row[8]+1.e-7
            if direct:
                assert abs(row[8]+ans.fun) < 1.e-6


def test_reconstruct_two_launch_bottleneck(bodies):
    from scipy.optimize import linprog
    p = bodies[151919]
    data = unpack(ROOT/"margins.json.gz")["cases"][2]
    rows = unpack(ROOT/"151919.json.gz")["rows"]
    assert len(data["open_cases"]) == 36 and not data["remaining"]
    for check in data["checks"][:36:5]:
        row = rows[check["idx"]]
        n, m = row[4:6]
        period, k, i, j = np.asarray(row[:4], int)
        mat, vel = motion.matrix(p, period)
        add = .05*vel[[i,j]]
        # Independent primal with both launch speeds as variables.
        a, b, limits = reference(p, period)
        aa = np.pad(a.toarray(), ((0, 2),(0,3)))
        aa[-2:, :-3] = -1.62*mat[[0,k],[i,j]]
        aa[-2:, -3:] = [[1,.62,1.62],[.62,1,1.62]]
        t = np.array([n,m])/30
        bb = np.r_[b, 1.62*add + .62*9.81*t[::-1]]
        eq = np.r_[np.zeros(4*period), t, 0.]
        limits += [(np.sqrt(2*9.81*.045), 9.81*t0) for t0 in t]+[(None,None)]
        ans = linprog(np.r_[np.zeros(4*period+2), -1.], A_ub=aa, b_ub=bb,
                      A_eq=eq[None], b_eq=[9.81*t@t/2], bounds=limits)
        assert ans.success
        assert -ans.fun == pytest.approx(check["margin"], abs=1.e-6)
        assert -ans.fun < 0


def test_evidence_and_brackets():
    for d in [unpack(ROOT/"margins.json.gz"), json.loads((ROOT/"results.json").read_bytes())]:
        for k, v in d["pins"].items():
            assert sha256(Path(k).read_bytes()).hexdigest() == v
    for d in unpack(ROOT/"margins.json.gz")["cases"]:
        low = d["groups"]["all"]["necessary"]
        assert low > .62
        assert low <= d["witness"]["e"] <= low+.000501


def test_equal_schedule_witnesses(bodies):
    evidence = json.loads((ROOT/"equal.json").read_bytes())
    for k,v in evidence["pins"].items():
        assert sha256(Path(k).read_bytes()).hexdigest() == v
    for r in evidence["cases"]:
        p = bodies[r["seed"]]
        q = np.asarray(r["command"])
        step = q-np.roll(q, 1, axis=1)
        assert abs(q).max() <= 34.+1.e-7
        assert abs(q+p[111:115, None]).max() <= 34.+1.e-7
        assert abs(step).max() <= 8.+1.e-7
        assert abs(step-np.roll(step, 1, axis=1)).max() <= 4.+1.e-7
        n = r["period"]
        total, k, i, j = np.asarray(r["selection"]["case"][:4], int)
        center = motion.matrix(p, total)[0][[0,k],[i,j]]@q.ravel()
        np.testing.assert_allclose(r["center"], center)
        a = np.asarray(r["launch"])
        t = n/30
        np.testing.assert_allclose(a.sum(), 9.81*t)
        assert a.min() >= np.sqrt(2*9.81*.045)-1.e-8
        e = r["feasible"]
        demand = (a-e*(9.81*t-a[::-1]))/(1+e)
        assert (center+np.asarray(r["bonus"])-demand).min() > 0.
        assert 0 <= r["bound"] < .001
