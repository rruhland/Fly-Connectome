"""CL1706. Necessary speed and an optimistic budget for alternating flights."""
import numpy as np
from . import moving_patch as patch
from .moving_patch import cycle, END, TICK

G = 9.81
KNOTS = (.05, .21, .25, .50, .75, .96, 1.)
EPSILON = 1.e-9


def demands(n, m, z, e=.62):
    """Vertical launch and incoming speeds at successive impacts, in m/s."""
    a, b = G*n/60, G*m/60
    launch = np.array([a+30*z/n, b-30*z/m])
    incoming = np.array([b+30*z/m, a-30*z/n])
    return launch, incoming, (launch-e*incoming)/(1+e)


def weights(n, m, e=.62, height=.045):
    """Return weight on first launch, lower bound and possible heights, n <= m."""
    a, b = G*n/60, G*m/60
    floor = np.sqrt(2*G*height)
    lo = np.maximum(n*(floor-a)/30, -m*b/30)
    hi = np.minimum(m*(b-floor)/30, n*a/30)
    weight = np.clip((n-e*m)/((n+m)*(1-e)), 0., 1.)
    first, second = demands(n, m, lo, e)[2]
    return weight, weight*first+(1-weight)*second, lo, hi


def matrix(p, count):
    """One linear map from a mean command period to every center speed."""
    roll = patch.roll_lever(p)*TICK*patch.roll_response(count)
    roll += sum(cycle.flex(roll, mode) for mode in p[128:138].reshape(2, 5))
    center = np.column_stack([cycle.delivery(p, count, "filtered"), roll])
    impulses = np.diff(p[31:58].reshape(3, 9), prepend=np.zeros((3, 1)), axis=1)
    omega = 30*TICK*8*np.hypot(abs(impulses).sum(), (END > .21)/.79)
    return center.reshape(count, len(END), -1), omega


def interpolation():
    """Weights for dual interpolation only. No interpolation of physical speeds."""
    k = np.searchsorted(END, KNOTS)
    np.testing.assert_allclose(END[k], KNOTS, atol=1.e-15)
    cols = np.eye(len(k))
    lin = np.stack([np.interp(END, KNOTS, v) for v in cols], axis=1)
    return (k[:, None]*len(END)+k).ravel(), np.kron(lin, lin)


class Support:
    """Reuse a single bounded command polytope as the objective changes."""

    def __init__(self, p, count):
        from scipy.optimize._highspy import _core as hi
        from scipy import sparse
        self.ids = np.arange(count*4, dtype=np.int32)
        identity = np.eye(count)
        d = sparse.kron(sparse.eye(4), identity-np.roll(identity, 1, axis=0))
        a = sparse.vstack((d, -d, d@d, -(d@d)), format="csr")
        a.eliminate_zeros()
        self.a = a
        self.b = np.repeat([8., 8., 4., 4.], 4*count)
        self.lo = np.repeat(np.maximum(-34., -34.-p[111:115]), count)
        self.hi = np.repeat(np.minimum(34., 34.-p[111:115]), count)
        self.lp = h = hi._Highs()
        for option, value in (("output_flag", False), ("threads", 1), ("solver", "simplex"),
                              ("presolve", "off"), ("dual_feasibility_tolerance", 1.e-10)):
            status = h.setOptionValue(option, value)
            assert status == hi.HighsStatus.kOk
        status = h.addVars(len(self.ids), self.lo, self.hi)
        assert status == hi.HighsStatus.kOk
        status = h.addRows(len(self.b), np.full_like(self.b, -np.inf), self.b,
                           a.nnz, a.indptr, a.indices, a.data)
        assert status == hi.HighsStatus.kOk
        self.ok = hi.HighsModelStatus.kOptimal
        self.calls = 0
        self.gap = 0.

    def bound(self, cost, dual):
        y = np.minimum(dual, 0.)
        residual = cost+(self.a.T@y.T).T
        return -y@self.b+np.maximum(residual*self.lo, residual*self.hi).sum(axis=1)+EPSILON

    def solve(self, cost):
        from scipy.optimize._highspy import _core as hi
        duals = []
        values = []
        for row in cost:
            status = self.lp.changeColsCost(len(row), self.ids, -row)
            assert status == hi.HighsStatus.kOk
            self.lp.run()
            if self.lp.getModelStatus() != self.ok:
                raise ArithmeticError(self.lp.getModelStatus())
            duals.append(self.lp.getSolution().row_dual)
            values.append(-self.lp.getObjectiveValue())
        y = np.minimum(np.array(duals), 0.)
        upper = self.bound(cost, y)
        delta = upper-np.array(values)
        assert delta.min() >= -1.e-7 and delta.max() < 1.e-5
        self.calls += len(values)
        self.gap = max(self.gap, delta.max())
        return y, upper
