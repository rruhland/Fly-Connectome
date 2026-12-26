"""CL1606. Score earlier movement responses using only an ordinary preparation."""
import numpy as np


def lag(command, encoder):
    """Return displacement left after subtracting the settled static response.

    Both arrays have shape (reads, 3). Each encoder sample is paired with
    the command in force immediately *before* it. The first and last reads
    are taken at rest. If the commanded endpoints match, abstain on that axis.
    """
    u = np.asarray(command, float)
    q = np.asarray(encoder, float)
    if u.shape != q.shape or u.ndim != 2 or u.shape[1] != 3 or len(u) < 2:
        raise ValueError('Expected matching pitch histories including both endpoints')
    x, y = u-u[0], q-q[0]
    moving = x[-1] != 0.
    fraction = np.divide(x, x[-1], out=np.zeros_like(x), where=moving)
    return moving*(y-fraction*y[-1])


def penalty(command, encoder, weights):
    """Compare predicted and realized lag in encoder counts per joint."""
    u = np.asarray(command, float)
    q = lag(u, encoder)
    history = np.lib.stride_tricks.sliding_window_view(
        np.pad(u-u[0], ((7, 0), (0, 0))), 8, axis=0)
    predicted = np.einsum('tjk,mjk->mtj', history[:, :, ::-1], weights)
    difference = np.array([lag(u, p) for p in predicted])-q
    return np.minimum(abs(difference), 4.).mean(2).sum(1)
