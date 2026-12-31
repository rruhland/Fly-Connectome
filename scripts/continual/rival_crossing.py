"""CL2025. Acquire a common posture from reachability in two learned skills."""
import numpy as np

from . import rival_patch as ordinary, rival_reserve as reserve


def speed(games):
    """Directional sustained speed from the measured arm, within each point."""
    rates = []
    for game in games:
        for point in game["points"]:
            q = np.asarray([o[2][:5] for o in point["obs"]])
            if len(q) > 8:
                rates.append((q[8:] - q[:-8]) / 8.)
    return np.percentile(np.vstack(rates), [1., 99.], axis=0)


def interval(bank, home, rates, high):
    keys, codes = bank
    eligible = np.array([reserve.late.enabled(f, "wait") for f in keys])
    keep = ((abs(keys[:, 0]) < .30) & (keys[:, 1] > 1.) &
            (keys[:, 2] > .35) & (eligible == high))
    z = codes[keep]
    clock = 60.*keys[keep, 2:3] + z[:, 10:11]
    # The two decoders spend different amounts of time blending final velocity.
    if high:
        turn = np.maximum(1., np.minimum(reserve.late.brake.SPAN, clock-5.))
        drive = turn*(.5+.48/6.) + 1.25
        target = z[:, :5]
    else:
        drive = 4.
        target = z[:, :5] + home
    end = target - drive*z[:, 5:10]
    duration = np.maximum(0., clock-drive-5.)
    lo = np.percentile(end-duration*rates[1], 95., axis=0)
    hi = np.percentile(end-duration*rates[0], 5., axis=0)
    return np.vstack((lo, hi)), len(end)


def shared(first, second):
    """Minimize the worst signed shortfall, respecting the ordinary interval."""
    lo, hi = first
    if np.any(lo > hi):
        raise ValueError("Inconsistent ordinary constraints")
    return np.clip(.5*(np.maximum(lo, second[0])+np.minimum(hi, second[1])), lo, hi)


def acquire(games, regular, high):
    rates = speed(games)
    home = np.array(games[0]["points"][0]["obs"][0][3][:5])
    first, n = interval(regular, home, rates, False)
    second, m = interval(high, home, rates, True)
    stance = shared(first, second)
    return stance, dict(speed=rates.tolist(), home=home.tolist(), stance=stance.tolist(),
                        ordinary=first.tolist(), high=second.tolist(), counts=[n, m])


class Direct:
    """Decode the ordinary learned movement from the reached reference."""
    def __init__(self, bank, home):
        self.keys, self.codes = bank
        self.home = np.array(home)

    def decode(self, f, ref, limits, role):
        if role != "travel":
            raise ValueError(role)
        ids, weights = ordinary.motor.address(self.keys, f)
        z = weights @ self.codes[ids]
        z[:5] += self.home - ref[:5]
        return ordinary.motor.decode(z, f[2]*60., ref, limits), None
