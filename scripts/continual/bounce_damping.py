"""Attenuate follow-up pitch commands using acknowledged and measured motion."""
import numpy as np


class Damping:
    """Leave the initial impulse alone. Never queue or reverse a joint step.

    All pitch vectors are radians relative to the first active sample.
    Separate reference and encoder origins exclude static sag. The three
    parallel axes add in pitch. Their vertical tangent is in metres/radian.
    """

    def __init__(self):
        self.previous = None

    def apply(self,step,offset,measured,vertical):
        last = self.previous
        self.previous = offset.copy()
        if last is None or not np.any(step):
            return step
        # Ramp up each direction from actual bus motion. Opposing commands
        # brake immediately, without continuing the old command for a tick.
        direction = np.sign(step)
        previous = np.maximum(0.,direction*(offset-last))
        out = direction*np.minimum(abs(step),previous+np.deg2rad(.68))
        # Limit the sum of projected upward increments without borrowing
        # room from a commanded descent that may be delayed or stalled.
        up = (out*vertical)>0.
        if not np.any(up):
            return out
        pending = np.maximum(0.,(offset-measured)*vertical)
        increment = out[up]*vertical[up]
        angle = -out[up].sum()
        height = increment.sum()
        # Taper over the last two strokes of room. Reducing to zero while
        # already beyond the band still permits every downward correction.
        scale = min(1.,max(0.,.038-offset@vertical)/(1.55*height),
                    max(0.,.024-pending.sum())/(1.4*height))
        if angle>0.:
            scale = min(scale,max(0.,np.deg2rad(6.5)+offset.sum())/(1.55*angle))
        out[up] *= scale
        return out
