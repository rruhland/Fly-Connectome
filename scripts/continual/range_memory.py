"""CL602. Regularize early monocular range with public optical bearings."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import update_transfer as panel, wrist_exchange as wrist, achieved_drop as base

ROOT = Path('artifacts/cl602_range_memory')
ROLES = ('estimate','project')
G = np.array([0.,0.,-4.905])


class Range:
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.active = True
        self.gram = np.diag([0.,0.,0.]+[1/.08**2]*3)
        self.rhs = np.zeros(6)
        self.first = None

    def read(self,t,mode,point,eye):
        if not self.active or mode!='outside' or t>.2 or point is None:
            self.active = False
            return point
        d = point-eye
        length = np.linalg.norm(d)
        if not np.isfinite(length) or length<1.e-5:
            raise ValueError('Invalid sight line')
        d = d/length
        fall = G*t*t
        if self.first is None:
            self.first = point.copy()
        if self.role=='estimate':
            parallel = np.outer(d,d)
            precision = (np.eye(3)-parallel)/.001**2+parallel/.02**2
            x = np.hstack((np.eye(3),np.eye(3)*t))
            self.gram += x.T@precision@x
            self.rhs += x.T@precision@(point-fall)
            expected = x@np.linalg.solve(self.gram,self.rhs)+fall
        else:
            expected = self.first+fall
        if not t:
            return point
        return eye+d*(d@(expected-eye))


def run(folder,slot,rigs,condition,roles,transform,files):
    original = wrist.vision.estimate
    write = base._write
    state = {}
    def install(survey,role,make,*args):
        state.update(memory=Range(role),trace=[])
        return transform(survey,role,make,*args)
    def observe(lens,outer,rays,k,role):
        point,mode = original(lens,outer,rays,k,role)
        adjusted = state['memory'].read(k/60,mode,point,lens.eye)
        if k<=12:
            state['trace'].append(dict(tick=k,mode=mode,outer=outer is not None,
                    left=k-1 in rays,right=k+1 in rays,
                    change_mm=None if point is None else float(1000*np.linalg.norm(adjusted-point))))
        return adjusted,mode
    def save(path,d):
        write(path,dict(d,range_trace=state['trace']))
    with (patch.object(panel.runner,'condition',condition),patch.object(panel.learned.source.prior,'RIGS',rigs),
          patch.object(wrist.vision,'estimate',observe),patch.object(base,'_write',save)):
        panel.runner.run(slot,folder,roles,install,(*files,Path(__file__),ROOT/'PROTOCOL.md',*(
            Path(m.__file__) for m in (panel,panel.job,panel.job.job,panel.job.experiment,
                panel.views,panel.job.source,panel.learned))))


def transform(survey,role,make,*args):
    return panel.job.transform(survey,'half',make,*args)


if __name__=='__main__':
    i = int(sys.argv[1])
    run(ROOT/str(i//2),i,panel.RIGS if i>=2 else panel.RIGS[::-1],
        lambda k:panel.condition(0,k),ROLES,transform,())
