"""CL1957. Alter the departure of an existing stroke via a local optical map."""
from dataclasses import dataclass
import numpy as np

from . import intercept_memory as memory
from .free_intercept import target

SHIFTS = dict(base=(0., 0., 0.), left=(-.25, 0., 0.), right=(.25, 0., 0.),
              down=(0., 0., -.25), up=(0., 0., .25), fast=(0., .25, 0.),
              slow=(0., -.25, 0.), float=(0., -.25, .25), low=(0., .25, -.25),
              soft=(0., -.14, .14), high=(0., -.42, .42))


@dataclass
class Drive:
    clock: float
    # Approximate joint changes giving each unit perturbation of departure velocity.
    tilt: np.ndarray
    speed: np.ndarray

    def write(self, tape, step, aim):
        # Hermite ramp from zero at tick four, crossing the target pose at
        # estimated contact with the selected speed. Release over four reads.
        aim = np.asarray(aim)
        elapsed = np.maximum(np.arange(len(tape)+1)-4., 0.)
        duration = self.clock-4.
        phase = np.minimum(elapsed/duration, 1.)
        tail = np.clip(elapsed-duration, 0., 4.)
        position = phase**2*(3.-2.*phase)
        velocity = phase**2*(phase-1.)*duration+tail*(1.-tail/8.)
        change = np.outer(position, self.tilt@aim)+np.outer(velocity, self.speed@aim)
        delta = np.diff(change, axis=0)/step
        return np.clip(tape+delta, -.8, .8)


def drive(arm, shift, bank, f, ref):
    index, weight = memory.address(bank[0], f)
    code = weight@bank[1][index]
    q = ref+code[:5]
    t = max(7., 60.*f[2]+code[10])
    pose = arm.pose(q)[0]
    jac = arm.tangent(q)
    sign = np.sign(pose[4])
    n, turn = sign*pose[3:], sign*jac[3:]
    center = pose[:3]+shift
    z = np.zeros((1, 12))
    z[0, 10] = code[10]/6.
    positions, incoming, _ = target(f, z)
    # Speed of the rigid surface at a point displaced from its center.
    speed = 60.*(n@jac[:3]-(positions[0]-center)@turn)
    impulse = max(4., 1.89*speed@code[5:10]-1.79*n@incoming[0])
    tangent = (np.eye(3)-np.outer(n, n))/impulse
    design = np.vstack((jac[:3]/.006, turn/.010, np.eye(5)/.10))
    rhs = np.vstack((np.zeros((3, 3)), tangent/.010, np.zeros((5, 3))))
    tilt = np.linalg.lstsq(design, rhs, rcond=None)[0]
    # Correct normal impulse due to the change of face orientation.
    face = n+1.79*incoming[0]@turn@tilt
    velocity = np.outer(speed, face)/(1.89*(speed@speed+4.))
    return Drive(float(t), tilt, velocity)
