"""CL928. Anticipate movement from public optical samples, then join a stroke."""
import numpy as np

from . import free_intercept as flight, intercept_memory as motor


def prefix(rate, count, ref, limits):
    """Causal smooth onset and taper, independent of when the cue arrives."""
    step, lo, hi = limits[:, :5]
    k = np.arange(count+1)
    area = flight.ramp(k, 4.)-flight.ramp(k-8., 4.)
    path = ref+area[:, None]*np.clip(rate, -.55*step, .55*step)
    path = np.clip(path, lo, hi)
    return np.diff(path, axis=0)/step, path[-1]


def bridge(tape, shift, ticks, step):
    """Pay back the early displacement before the impact portion of the stroke."""
    if not shift.any():
        return tape.copy()
    horizon = max(4., np.floor(ticks)-8.)
    k = np.arange(len(tape)+1)
    remaining = 1.-(flight.ramp(k, 2.)-flight.ramp(k-horizon+2., 2.))/(horizon-2.)
    return np.clip(tape+np.diff(remaining)[:, None]*(shift/step), -.8, .8)


def correction(arm, shift, ref, code, f):
    """One differential inverse from the learned optical joint-to-tool map."""
    q = ref+code[:5]
    pose = arm.pose(q)[0]
    z = np.zeros((1, 12))
    z[0, 10] = code[10]/6.
    target = flight.target(f, z)[0][0]
    separation = target-pose[:3]-shift
    n = pose[3:]
    tangent = separation-n*(n@separation)
    distance = np.linalg.norm(tangent)
    if distance <= .055:
        return float(distance), np.zeros(5)
    # Keep the plane depth and face direction close to the original stroke.
    J = arm.tangent(q)
    plane = n@J[:3]-separation@J[3:]
    A = np.vstack((J[:3], 3.*plane, .14*J[3:]))
    rhs = J[:3].T@(tangent*(1.-.040/distance))
    delta = np.linalg.solve(A.T@A+.035**2*np.eye(5), rhs)
    return float(distance), np.clip(delta, -.25, .25)


def adjust(code, delta, reference, advanced, budget, clock, limits):
    """Use only available approach travel, allowing the old stroke's speed."""
    t = max(7., clock+code[10])-4.5
    _, lo, hi = limits[:, :5]
    v = code[5:10]
    travel = np.maximum(abs(code[:5]-4.*v), budget*t)
    original = reference+code[:5]
    q = np.clip(original+delta, advanced+4.*v-travel, advanced+4.*v+travel)
    q = np.clip(q, lo, hi)
    return motor.decode(np.r_[q-advanced, code[5:]], clock, advanced, limits)
