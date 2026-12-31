"""CL2054. Continuous three-joint proposal at the first activation. No simulator."""
import numpy as np


def features(optical, state, reference):
    """Rows contain height, speed, offset, drift, right, age, interval and freshness."""
    h, s, y, drift, _, age, interval, _ = np.asarray(optical).T
    x = np.column_stack([(h-.18)/.05, (s+.60)/.40, y/.03, drift/.10,
                         (age-.020)/.015, (interval-.040)/.020,
                         (state[:, 0]-.65)/.10, state[:, 1]/.05, state[:, 2]/.50, state[:, 3]])
    x = np.column_stack([x, reference/4.]).clip(-2., 2.)
    return np.column_stack([np.ones(len(x)), x, x[:, 0]*x[:, 1], x[:, 1]*x[:, 4],
                            x[:, 8]*x[:, 0], x[:, 8]*x[:, 1]])


def proposal(coefficients, optical, state, reference):
    if coefficients is None:
        return np.asarray(reference).copy()
    x = features(optical, state, reference)
    if not np.isfinite(x).all() or not np.isfinite(coefficients).all():
        raise ValueError("Non-finite evidence")
    return np.rint(4.*np.tanh(3.*(x @ np.asarray(coefficients))))


def ridge(x, target):
    n, d = x.shape
    penalty = np.eye(d)*.025
    penalty[0, 0] = 0.
    return np.linalg.solve(x.T@x/n+penalty, x.T@target/n)
