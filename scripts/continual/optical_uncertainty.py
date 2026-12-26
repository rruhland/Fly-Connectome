"""CL1565. Qualify a carried optical correction with prequential packet errors."""
from bisect import insort
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import packet_calibration as cal

ROOT = Path('artifacts/cl1565_optical_uncertainty')
LOCK = '0b7f85b5f30a25752c5a544d78a46269bcb998b1d928c41d46de6d1f411e4b23'
MODES = ('rolling','unit','raw','online','guard','frozen','cold','fix_radius','fix_fit','corrected')


def distance(a,b):
    return float(np.max(abs(np.subtract(a,b)[:3]/cal.SCALE[:3])))


class Model:
    def __init__(self):
        self.fit = cal.Calibration()
        self.errors = []

    def radius(self):
        n = len(self.errors)
        k = (9*(n+1)+9)//10
        return self.errors[k-1] if k<=n else None

    def observe(self,sample,label):
        if sample is not None and label is not None:
            insort(self.errors,distance(self.fit.predict(sample),label))
            self.fit.add(sample,label)


class Reader:
    """No motor, tape, simulator state, labels or outcomes in the decision."""
    def __init__(self,practice):
        self.frozen = deepcopy(practice)
        self.online = deepcopy(practice)
        self.cold = Model()

    def read(self,old,sample):
        scores = {}
        for name,estimate,radii in (
            ('guard',self.online,self.online),('frozen',self.frozen,self.frozen),
            ('cold',self.cold,self.cold),('fix_radius',self.online,self.frozen),
            ('fix_fit',self.frozen,self.online),
        ):
            radius = radii.radius()
            d = distance(old,estimate.fit.predict(sample)) if sample is not None else None
            selected = radius is not None and d is not None and d>radius
            scores[name] = dict(radius=radius,distance=d,selected=selected,n=radii.fit.n)
        return scores

    def observe(self,sample,label):
        for model in (self.online,self.cold):
            model.observe(sample,label)


def routes(scores):
    route = {name:name for name in MODES[:4]}
    route.update({k:'raw' if v['selected'] else 'rolling' for k,v in scores.items()})
    route['corrected'] = 'online' if scores['guard']['selected'] else 'rolling'
    return [route[name] for name in MODES]
