"""CL1971. Causal shaping of the visible opponent response."""
from collections import deque
import numpy as np


class Ramp:
    def __init__(self,mode,begin,limits,previous):
        self.mode = mode
        self.step,self.lo,self.hi = limits
        self.previous = np.array(previous)
        self.ref = begin.copy()
        self.goals = deque([begin.copy() for _ in range(4)],maxlen=4)
        self.aim = begin.copy()

    def issue(self,goal,speed):
        step = self.step
        if self.mode=="filter" and speed==.48:
            self.aim += step*np.clip((goal-self.aim)/step,-speed,speed)
            self.goals.append(self.aim.copy())
            command = (np.mean(self.goals,axis=0)-self.ref)/step
        elif self.mode=="brake":
            # Critical damping of each joint with a shared acceleration budget.
            want = (goal-self.ref)/step
            cap = np.sqrt(.26*np.abs(want))
            bound = np.minimum.reduce([np.abs(want)*.39,cap,np.full(5,speed)])
            change = np.sign(want)*bound-self.previous
            command = self.previous + np.clip(change,-.18,.18)
        else:
            command = (goal-self.ref)/step
        out = np.clip(command,-speed,speed)
        if self.mode=="brake":
            out = np.clip(out,(self.lo-self.ref)/step,(self.hi-self.ref)/step)
        self.ref = self.ref+out*step
        self.previous = out
        return out


def prepare(mode,anchor,initial,limits,prior,remaining,packets,sign):
    movement = Ramp(mode,initial,limits,prior)
    target = anchor+np.array([.55*sign,.68,1.15,-.08,.25*sign])
    curve = [movement.issue(target,.48) for _ in range(remaining)]
    first,side = None,0
    for k,x in enumerate(packets):
        if first is None and x is not None and x[4]<-.85:
            first = k
            if k<=14 and x[2]<1.12 and x[1]<1.20:
                side = int(np.sign(x[0]+.6*x[3]))
        if first is None and k<14:
            goal = target
        elif side and k-first<9 and side==sign:
            goal = anchor+np.array([1.15*sign,.75,1.36,-.07,.87*sign])
        else:
            goal = anchor
        curve.append(movement.issue(goal,.65))
    return np.array(curve),movement.ref
