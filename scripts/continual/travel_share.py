"""CL1906. Rescale an upward pitch request as the other joints run low on travel."""
import numpy as np


SETS = ("S", "E", "W", "SE", "SW", "EW", "SEW")
RULES = ("share", "limit", "assist")
ROLES = ("base", *(f"{rule}_{axes}" for rule in RULES for axes in SETS))
SELECT = np.array([[axis in role.partition("_")[2] for axis in "SEW"] for role in ROLES])
PEERS = np.where(SELECT.all(1, keepdims=True), True, ~SELECT)
LIMIT = np.array([role.startswith(("share_", "limit_")) for role in ROLES])
ASSIST = np.array([role.startswith(("share_", "assist_")) for role in ROLES])


def requests(origin, issued, proposed):
    """One row per independent intervention. All inputs in motor counts.

    The pitch limit binds both the excursion from the starting command and the
    absolute offset. Negative increments lift. The existing motor must still
    apply its own braking, age and acceleration limits to the returned request.
    """
    origin, issued, proposed = map(lambda a: np.asarray(a, dtype=float), (origin, issued, proposed))
    if origin.shape != (3,) or issued.shape != SELECT.shape or proposed.shape != SELECT.shape:
        raise ValueError("Expected starting pitch and one public position and rate per role")
    if (not all(np.isfinite(v).all() for v in (origin, issued, proposed))
            or np.max(np.abs(proposed)) > 8 or np.max(np.abs(issued)) > 34
            or np.max(np.abs(issued-origin)) > 34):
        raise ValueError("Invalid pitch reference or proposal")
    room = issued - np.maximum(-34., origin-34.)
    remaining = (room * PEERS).sum(axis=1) / PEERS.sum(axis=1)
    weight = ASSIST * np.clip((20.-remaining)/12., 0., 1.)
    limited = np.maximum(proposed, np.where(LIMIT[:, None], -4., -8.))
    mix = limited - weight[:, None] * (8.+limited)
    return np.where(SELECT & (proposed < 0), np.floor(.5+mix), proposed)
