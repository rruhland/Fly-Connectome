"""CL1827. Causal common-mode acceleration penalty. Independent of simulation."""
import numpy as np

from . import cycle_reserve_motor as motor

GAINS = (.125, .20, .275, .35, .425, .50)
LEADS = (-.5, -.25, 0., .25, .5, .75, 1.)


def correct(target, v, previous, gain, shared):
    """Rates in encoder counts per exchange. Apply before ordinary final bounds."""
    d = np.clip(target, np.maximum(-8, v-4), np.minimum(8, v+4))
    residual = d-2*v+previous
    return d-gain*(residual.mean() if shared else residual)


def profile(clock):
    """Ramp over one public return period after engagement."""
    if not len(clock):
        return np.empty(0)
    return np.clip(-5*np.log(clock[:, 2])/clock[0, 1], 0., 1.)


def inputs(x, frames, fitted, settings):
    """Supply phase coefficients and the smoothing gain. No private features."""
    switch, _ = motor.rate.clock(frames)
    out = np.repeat(x[None], len(settings), axis=0)
    if np.any(out[:, :, 10::11]) or np.any(out[:, :, 11::11]):
        raise ValueError("The coefficient slots must be free")
    if switch is None:
        return out, None, None
    clock, _ = motor.track(frames, switch)
    ramp = profile(clock)
    bases = {}
    for j, (kind, gain, lead) in enumerate(settings):
        if kind == "ordinary":
            continue
        if kind not in ("shared", "axis"):
            raise ValueError("Unknown feedback")
        if lead not in bases:
            c = clock.copy()
            c[:, 0] += lead*ramp/c[:, 1]
            b = motor.rate.design(c, fitted["taps"])
            bases[lead], = motor.rate.controls(x, switch, b, [fitted["base"]])
        out[j] = bases[lead]
        out[j, switch:, 10] = ramp*gain
        out[j, switch:, 11] = float(kind == "shared")
    return out, switch, clock
