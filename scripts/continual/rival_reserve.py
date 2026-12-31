"""CL2006. Reserve wrist travel from an observed slow, high departure."""
import numpy as np

from . import rival_center as late


def warning(packet, hint):
    """Use only the optical packet and prior forecast at recovery +8."""
    if packet is None or hint is None:
        return False
    return bool(packet[2] > 1.50 and 1.6 < packet[4] < 2.4 and packet[5] > 1.
                and abs(packet[3]) < .80 and hint[1] <= 1.16 and abs(hint[0]) < .30)


class Reserve:
    """Decelerate from ongoing recovery and settle at the practice stance."""
    def __init__(self, stance, limits, ref, last):
        self.step, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.last = np.asarray(last[:5])
        z = np.r_[stance, np.zeros(5), 46.]
        self.path = late.brake.curve(z, np.asarray(ref[:5]), self.last*self.step, 46)
        self.k = 0

    def issue(self, ref):
        self.k += 1
        target = np.clip(self.path[min(46, self.k)], self.lo, self.hi)
        desired = (target-np.asarray(ref[:5]))/self.step
        self.last = np.clip(self.last+np.clip(desired-self.last, -.20, .20), -.8, .8)
        return self.last


class Rejoin:
    """Rejoin a parallel ordinary reference when the warning was unneeded."""
    def __init__(self, f, ref, ordinary, limits):
        self.step, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.original = np.array(ordinary[:5])
        self.offset = np.asarray(ref[:5])-self.original
        self.end = int(np.clip(60.*f[2]-11., 6., 23.))

    def issue(self, k, ref, prior):
        self.original = np.clip(self.original+self.step*np.array(prior[:5]), self.lo, self.hi)
        fraction = min(1., (k+1.)/self.end)
        weight = (1.-fraction)**2*(1.+2.*fraction)
        target = self.original+weight*self.offset
        return np.clip((np.clip(target, self.lo, self.hi)-np.asarray(ref[:5]))/self.step, -.8, .8)


def drive(bank, limits, f, previous, role):
    return late.Drive(bank, limits, f, previous, "brake", role != "initial")
