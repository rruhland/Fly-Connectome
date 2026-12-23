"""Estimate the time course of a possible lift using prior joint feedback."""
import numpy as np

from .bounce_pitch import PITCH
from .bounce_retain import Retained


def step_size(home,limits):
    """Common diagnostic step clipped to the local pitch limits. Radians."""
    room = np.maximum(0.,home[PITCH]-limits[PITCH,0])
    return -np.minimum(np.deg2rad(1.5),room)


class Window(Retained):
    """The probe runs in the response bank only. It never changes a reference."""
    def __init__(self,home,limits,tangent,prior=None):
        super().__init__(prior)
        self.probe = step_size(home,limits)
        self.vertical = tangent[2,PITCH].copy()
        q,v,queue = self.q,self.velocity,self.queue
        speeds = []
        for _ in range(6):
            q,v,queue = self.step(q,v,queue,np.degrees(self.probe))
            speeds.append(np.radians(v)*self.vertical)
        self.speeds = np.array(speeds)

    def response_weights(self,mode="carry"):
        """Estimate model probabilities independently for each pitch axis."""
        if mode=="local":
            return self.weights()
        if mode not in ("carry","rotated"):
            raise ValueError("Unknown window weights")
        cost = self.preference(rotate=mode=="rotated")
        weights = np.exp(-(cost-cost.min(axis=0))/.32)
        return weights/weights.sum(axis=0)

    def curve(self,mode="carry"):
        if mode=="fixed":
            return self.speeds.mean(axis=1).sum(axis=1)
        return (self.speeds*self.response_weights(mode)).sum(axis=(1,2))

    def peak(self,mode="carry"):
        """Center of the near-peak band in 60 Hz table ticks."""
        speed = self.curve(mode)
        if max(speed)<.01:
            return 4.
        mass = np.maximum(0.,speed-.8*max(speed))
        return float(np.average(np.arange(2,13,2),weights=mass))

    def lead(self):
        """Only for the follow-up clock, up to four additional table ticks."""
        return float(np.clip(self.peak(),0.,8.))
