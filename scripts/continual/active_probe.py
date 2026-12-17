"""CL389. Estimate the delivered joint increment map from a short encoder probe."""
import numpy as np

COUNT = 2 * np.pi / 4096
DWELL = 4
STOP = 45


def commands():
    """Inward offset keeps the first and last moves off the two lower stops."""
    h = np.ones((1, 1))
    for _ in range(3):
        h = np.kron(h, [[1., 1.], [1., -1.]])
    positions = .2 * h[:, 1:6] + [0., .38, .38, 0., 0.]
    u = np.zeros((STOP, 5))
    u[:8 * DWELL:DWELL] = np.diff(positions, axis=0, prepend=np.zeros((1, 5)))
    u[8 * DWELL] = -positions[-1]
    return u


def response(counts, stride):
    """Rows are output joints. Use only samples up to the final dwell."""
    ticks = np.arange(1, 9) * DWELL
    x = np.cumsum(commands(), axis=0)[ticks - 1]
    y = np.asarray(counts)[ticks] * COUNT / stride
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    return np.linalg.solve(x.T @ x, x.T @ y).T


def estimate(counts, stride, calibration):
    return np.linalg.solve(calibration, response(counts, stride))


def issue(desired, mapping):
    return np.clip(np.asarray(desired) @ np.linalg.inv(mapping).T, -.8, .8)


def delivery_score(desired, mapping, actual):
    """Offline grading only. Never expose the actual interface to the estimator."""
    delivered = np.clip(issue(desired, mapping) @ actual.T, -.8, .8)
    err = delivered - desired
    rms = np.sqrt(np.mean(err**2, axis=(1, 2)))
    return dict(rms=float(np.sqrt(np.mean(err**2))), by_tape=rms.tolist())


def compare(desired, mapping, raw, actual):
    scores = {}
    for name, m in [('unchanged', np.eye(5)), ('calibrated', mapping),
                    ('raw', raw), ('exact', actual)]:
        s = delivery_score(desired, m, actual)
        scores[name] = s
        delta = np.asarray(s['by_tape']) - scores['unchanged']['by_tape']
        s.update(helped=int(sum(delta < -1e-10)), hurt=int(sum(delta > 1e-10)))
    return scores
