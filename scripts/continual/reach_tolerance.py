"""CL1920. Select correction axes from the first comparable public forecast."""
import numpy as np

from . import branch_servo as motor
from .forked_intercept import side

RADIUS = .05


def valid(reader, x):
    try:
        return reader.read(x)
    except ValueError as exc:
        if str(exc) != 'no arrival':
            raise
        return None


def lesson(obs, arm, shift):
    # CL223 can lack an arrival on the first weak incoming velocity estimate.
    reader = motor.Arrival(-1.53)
    usable = [[credit, x if valid(reader, x) is not None else None, q, ref]
              for credit, x, q, ref in obs]
    # Keep close post-plane camera samples when estimating the practiced contact.
    for a, b in zip(usable, obs):
        if b[1] and b[1][1] <= -1.53:
            a[1] = b[1]
    return motor.Practice(usable, arm, shift)


def choose(dx, radius=RADIUS):
    return 'full' if dx is not None and abs(dx) > radius else 'timing'


class Player:
    def __init__(self, choice, practices, beta, arm, role='adaptive', radius=RADIUS):
        self.choice, self.role, self.radius = choice, role, radius
        self.servo = motor.Servo(choice, practices, beta, arm, role)
        self.dx = self.first = self.reader = None

    def command(self, x, q, ref):
        a, servo = self.choice, self.servo
        k = servo.k
        if self.role == 'unchanged':
            return servo.command(x, q, ref)
        if a.branch is None and side(x):
            a.branch = int((side(x) == 1) != a.positive)
            a.read = k
            self.reader = motor.Arrival(servo.practice[a.branch].plane)
        if a.branch is not None:
            p = servo.practice[a.branch]
            y = valid(self.reader, x)
            if y is None:
                x = None
            elif self.first is None and k < len(p.forecast) and p.forecast[k] is not None:
                self.dx = float(y[0]-p.forecast[k][0])
                self.first = k
                if self.role == 'adaptive':
                    servo.mode = choose(self.dx, self.radius)
        return servo.command(x, q, ref)
