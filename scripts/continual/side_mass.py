"""CL1793. Estimate the projected cross-section on earlier ordinary detections."""
from pathlib import Path

import numpy as np

from . import side_mix

ROOT = Path('artifacts/cl1793_side_mass')


def consistent(mark,r,area):
    return bool(mark and area is not None and
                abs(np.sqrt(area)-np.sqrt(mark['area']))*r<=.75)


class Reader:
    def __init__(self):
        self.views = []
        self.history = []
        self.setup = None
        self.lessons = []

    def read(self,t,im,ball):
        if self.history and self.history[-1][0]>=t:
            raise ValueError('Repeated or late observation')
        if self.setup is None:
            if ball is not None:
                self.views.append((im.copy(),ball))
                self.history.append((t,ball))
            if len(self.views)==5:
                self.setup = side_mix.calibration(self.views)
                self.pause = float(np.median([x[1] for _,x in self.views]))
                self.views.clear()
            return
        color,r,_ = self.setup
        f = side_mix.predict(self.history,t,r)
        mark = side_mix.locate(im,self.setup,f) if f is not None else None
        area = float(np.median(self.lessons)) if self.lessons else None
        out = dict(n=len(self.lessons),area=area,mark=mark,
                   forecast=None if f is None else f.tolist(),color=color.tolist(),radius=r)
        if ball is not None:
            if mark and np.linalg.norm(np.subtract(mark['center'],ball[:2]))<=.5*r:
                if 1.8*r<=mark['center'][1]-self.pause<=5.5*r:
                    self.lessons.append(mark['area'])
            self.history.append((t,ball))
        return out
