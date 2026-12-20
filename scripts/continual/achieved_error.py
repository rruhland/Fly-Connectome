"""CL645. Update goal corrections as soon as requested effects become observable."""
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import follow_motion as skill
from .follow_motion import bridge,job,Follow

ROOT = Path('artifacts/cl645_achieved_error')
ROLES = ('rolling','frozen','carry','reset','scrambled','last')


class Memory:
    def __init__(self,role):
        self.role = role
        self.gram = .5*np.eye(6)
        self.rhs = np.zeros(6)
        self.previous = np.zeros(5)
        self.n = 0

    def read(self,x):
        if self.role=='last':
            return self.previous
        return np.clip(x@np.linalg.solve(self.gram,self.rhs),-.25,.25)

    def write(self,x,change,error):
        if self.role=='frozen':
            return
        if self.role=='scrambled':
            error = np.roll(error,1)
        self.previous = np.clip(error,-.25,.25)
        self.gram += x.T@x
        self.rhs += x.T@np.clip(change+error,-.25,.25)
        self.n += 1


class Controller:
    def __init__(self,mem,stride,coef,codes,ticks):
        self.mem,self.stride = mem,stride
        self.codes = codes.copy()
        self.ticks = ticks
        self.trace = []
        self.actor = Follow(stride,coef,self.codes,ticks)
        self.i = 0
        self.last = None

    def __call__(self,j,q,ref):
        if j==0:
            self.initial = ref.copy()
            self.begin = self.mem.n
        elif self.i and j==self.ticks[self.i-1]:
            error = (self.goal-q)/self.stride
            self.trace.append([j,self.mem.n,float(np.mean(abs(error))),self.change.tolist()])
            self.mem.write(self.x,self.change,error)
        if j==0 or j==self.ticks[self.i-1]:
            if self.i<len(self.ticks):
                code = self.codes[self.i]
                h = self.ticks[self.i]-j
                # Desired encoder state is specified before the correction.
                self.goal = self.initial+self.stride*(code[0]+code[1])
                v = np.zeros(5) if self.last is None else (q-self.last)/self.stride
                self.x = np.stack(((self.goal-q)/(h*self.stride),(q-ref)/self.stride,v,
                                   code[1],code[2],code[3]),axis=1)
                self.change = self.mem.read(self.x)
                code[0] += self.change
                self.i += 1
        self.last = q.copy()
        return self.actor(j,q,ref)


class Stream(skill.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(skill.__file__)))
        self.banks = [Memory(k) for k in ROLES[1:]]

    def start(self,leg):
        if leg==0:
            self.banks[2] = Memory('reset')
        self.before = deepcopy(self.banks)
        self.nominal = None

    def actors(self,key):
        # Shifted probes fork from exactly the same pre-movement memories.
        policies = super().actors(key)
        template = policies[1]
        pairs = [(template.t,template.code),*template.next]
        ticks,values = map(np.stack,zip(*pairs))
        mem = self.banks if self.nominal is None else deepcopy(self.before)
        players = [Controller(m,self.stride,self.prior[0],values,ticks) for m in mem]
        if self.nominal is None:
            self.nominal = players
        return players

    def log(self):
        return [dict(begin=p.begin,end=p.mem.n,trace=p.trace) for p in self.nominal]


def run(slot):
    ex = job.exercise
    def exercise(t,env,cut,key,tape,model,info,p):
        model.start(info['leg'])
        d = ex(t,env,cut,key,tape,model,info,p)
        return dict(d,logs=model.log())
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES,exercise=exercise),patch.object(bridge,'Bank',Stream):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
