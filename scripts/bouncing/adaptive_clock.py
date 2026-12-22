"""Self-supervised selection from concurrent optical clocks. No motor input."""
import numpy as np

from .cameras import Track
from .jitter_score import Pace


class Adaptive:
    def __init__(self):
        self.tracks = [Track(),Track()]
        self.pace = Pace()
        self.preference = 0.

    def observe(self, received, ball, blade=None):
        chosen = int(self.preference>0)
        estimates,errors = [],[]
        for track,t in zip(self.tracks,(received,self.pace.read(received))):
            forecast = track.view.predict(t)
            if forecast is not None and ball is not None:
                errors.append(float(np.linalg.norm(forecast-ball[:2])))
            row = track.sample(t,ball,blade)
            estimates.append(row["state"])
        self.preference *= .87
        if len(errors)==2:
            difference = np.log1p(errors[0])-np.log1p(errors[1])
            self.preference += float(np.clip(difference,-1.,1.))
        return chosen,estimates,errors
