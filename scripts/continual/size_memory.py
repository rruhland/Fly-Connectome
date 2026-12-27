"""CL1826. Predict apparent width from current closing speed, with no fitted labels."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Mark:
    t: float
    x: float
    y: float
    r: float
    visible: bool = True
    active: bool = True


class Memory:
    def __init__(self):
        self.matrix = np.eye(2)
        self.vector = np.zeros(2)
        self.n = 0

    def forecast(self,v):
        # All units relative to the apparent held radius, times in seconds.
        return float(1.+np.array([1.,v/70.])@np.linalg.solve(self.matrix,self.vector))

    def update(self,left,right):
        if left is None or right is None or not left.visible or not right.visible:
            return
        if not (.65<left.r<1.45 and .65<right.r<1.45):
            return
        dt = right.t-left.t
        if not (.015<=dt<=.085 and abs(right.x-left.x)<=1.65):
            return
        v = (right.y-left.y)/dt
        if 0.<v<=150:
            x = np.array([1.,v/70.])
            self.matrix += np.outer(x,x)
            self.vector += x*(right.r-1.)
            self.n += 1


def evidence(a,b,c,learner):
    if a is None or b is None or c is None:
        return False,None
    t,dt = b.t-a.t,c.t-b.t
    if not (.015<=t<=.085 and .015<=dt<=.085):
        return False,None
    v = (c.y-b.y)/dt
    vy = (b.y-a.y)/t
    dx = c.x-b.x-(b.x-a.x)*dt/t
    dy = (v-vy)*dt-.5*(9.81/.02)*dt*(t+dt)
    ok = (c.visible and vy>8. and 20.<v<150. and abs(dx)<.60 and abs(dy)<.68)
    return ok,learner.forecast(v)


def candidates(a,b,c):
    if c is None:
        return {}
    out = dict(true=c)
    for i,f in [('x',1.),('y',1.)]:
        for s in (1,-1):
            out[f'{i}{s}'] = replace(c,**{i:getattr(c,i)+s*f})
    out.update(large=replace(c,r=1.1*c.r),small=replace(c,r=.9*c.r))
    if b is not None:
        out['hold'] = replace(b,t=c.t,visible=c.visible)
    return out


def replay(drops,carry):
    learner = Memory()
    rows = []
    for i,marks in enumerate(drops):
        if not carry:
            learner = Memory()
        count = 0
        for j,c in enumerate(marks):
            earlier = marks[j-2] if j>=2 else None
            last = marks[j-1] if j else None
            if c is not None and c.active:
                checks = {}
                for label,m in candidates(earlier,last,c).items():
                    ok,rhat = evidence(earlier,last,m,learner)
                    checks[label] = dict(path=ok,held=ok and abs(m.r-1.)<=.13,
                          predict=ok and abs(m.r-rhat)<=.13,
                          estimated=rhat,observed=m.r,ordinary=.65<m.r<1.45)
                big = c.r>=1.45
                rows.append(dict(drop=i+51,j=j,large=big,first=big and count==0,checks=checks,n=learner.n))
                count += int(big)
            learner.update(last,c)
    return rows
