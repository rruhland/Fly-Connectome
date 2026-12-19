"""CL606. Infer initial speed from bearing changes during a partial first track."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import range_cross as trial
from .range_cross import start,panel

ROOT = Path('artifacts/cl606_late_range')
ROLES = ('raw','project','moving')
original = start.wrist.vision.estimate


def delay(lens,outer,rays,k,role):
    if k==0:
        return None,'missing'
    available = {t:rays[t] for t in (k-1,k+1) if t>1 and t in rays}
    return original(lens,outer,available,k,role)


class Read:
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.start = self.first = None
        self.active = role!='raw'
        self.num = 0.
        self.den = 1.e-6

    def read(self,t,mode,point,eye):
        if not self.active:
            return point
        if self.first is None:
            if point is None:
                return None
            self.start,self.first = t,point.copy()
        dt = t-self.start
        if dt>.2 or mode!='outside' or point is None:
            self.active = False
            return point
        if dt==0:
            return point
        d = point-eye
        d = d/np.linalg.norm(d)
        expected = self.first+start.G*dt**2
        if self.role=='moving':
            axis = (np.array([0.,0.,1.])-d*d[2])*dt
            self.num += float(axis@(eye-expected))
            self.den += float(axis@axis)
            expected[2] += self.num/self.den*dt
        return eye+d*(d@(expected-eye))


def transform(survey,role,make,*args):
    return panel.job.transform(survey,'half',make,*args)


if __name__=='__main__':
    with patch.object(start,'Range',Read),patch.object(start.wrist.vision,'estimate',delay):
        start.run(ROOT,int(sys.argv[1]),trial.RIGS,trial.condition,ROLES,transform,
                  (Path(__file__),Path(trial.__file__)))
