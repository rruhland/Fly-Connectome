"""CL1747. Online calibration in the moving wrist reference frame."""
from dataclasses import dataclass, field
from math import sqrt
from statistics import median

from . import resting_pitch


def clip(x, bound):
    return max(-bound, min(bound, x))


def evidence(detections, leveling, command, encoder, anchor):
    """Called once after a drop. Rigid wrist motion is already in the encoders."""
    g = resting_pitch.gravity(detections)
    raw = leveling.get('raw')
    return dict(vertical=leveling['angle']+g if g is not None else None,
                blade=raw['angle'] if raw else None,
                command=sum(command), encoder=sum(encoder), anchor=anchor)


@dataclass
class Alignment:
    """Accumulate orientation and actuator evidence without storing a motor program."""
    mode: str = 'learn'
    vertical: list = field(default_factory=list)
    wrist: list = field(default_factory=list)
    degree2: float = 1.
    cross: float = 1.
    shift: float = 0.

    def update(self, x):
        if self.mode == 'once' and self.vertical and self.wrist:
            return
        self.degree2 += x['command']**2
        self.cross += x['command']*x['encoder']
        if x['vertical'] is not None:
            self.vertical.append(x['vertical'])
        if x['blade'] is not None:
            self.wrist.append(x['blade']-x['encoder']-x['anchor'])

    def read(self, anchor):
        n = min(len(self.vertical), len(self.wrist))
        gain = 1.+clip(self.cross/self.degree2-1., .35)
        if self.mode == 'unit':
            gain = 1.
        if not n:
            return dict(shift=0., support=0, aim=anchor, gain=gain, goal=0.)
        offset = median(self.wrist)-median(self.vertical)
        angle = anchor+offset
        change = angle/gain-anchor
        # Smooth attenuation on the scale of the camera error, in degrees.
        sigma = sqrt(.2**2+.4**2/n)
        goal = change*change**2/(change**2+sigma**2)
        if self.mode == 'reverse':
            goal = -goal
        self.shift = clip(self.shift+clip(goal-self.shift, .8), 1.5)
        return dict(shift=self.shift, support=n, aim=angle, gain=gain, goal=goal)
