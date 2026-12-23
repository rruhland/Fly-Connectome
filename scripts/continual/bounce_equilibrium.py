"""Separate static hold error from movement relative to the loaded pose."""
from collections import deque

import numpy as np

from .bounce_body import vector


class Equilibrium:
    """Estimate only during initial hold. Use one fixed origin during play."""
    def __init__(self,*,translate=True,trim=False):
        self.translate = translate
        self.trim = trim
        self.recent = deque(maxlen=7)
        self.offset = np.zeros(5)

    def hold(self,measured,reference):
        delta = vector(measured)-vector(reference)
        self.recent.append(delta)
        # The return controller already expects a small settled deviation.
        # Do not subtract larger excursions or sub-count noise.
        median = np.median(self.recent,axis=0)
        resolved = (abs(median)>=np.deg2rad(.15))&(abs(median)<=np.deg2rad(1.5))
        self.offset = np.where(resolved,median,0.)

    def relative(self,measured):
        return vector(measured)-self.offset if self.translate else measured

    def room(self,maximum):
        if not self.trim:
            return maximum
        # Reserve 0.25° inside the 1.5° return tolerance for encoder
        # variation. Do not add travel when an offset has the other sign.
        return np.clip(np.deg2rad(1.25)-self.offset[1:4],0.,maximum)
