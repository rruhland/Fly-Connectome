"""CL278. Factor two kinds of evidence and compose their effects at the joint."""
import numpy as np
from . import surface_memory as table,tool_memory as tool

ROLES = ('full','reset','surface','tool','cold','wins','faults','informed','always')


class Player:
    def __init__(self,base,arm,practice,role):
        self.base = base
        self.arm = arm
        self.role = role
        self.surface = table.Memory()
        self.tool = tool.Memory(practice,'cold' if role=='cold' else 'full')

    def choose(self,h,informed=None):
        f,d = table.forecast(self.base,h)
        theta,active = self.surface.read()
        if self.role in ('reset','tool','always'):
            theta = np.zeros(2)
            active = self.role=='always'
        pred = f+d@theta
        a,likelihood = self.tool.choose(pred)
        if self.role in ('reset','surface'):
            a = 0
        elif self.role=='informed':
            assert informed is not None
            a = informed
        else:
            assert informed is None
        self.pending = d,f,likelihood
        tape,j = self.move(h,pred,active,tool.STEPS[a]*.16)
        return tape,dict(a=int(a),j=int(j),theta=theta.tolist(),drive=bool(active),
                         prob=self.tool.prob.tolist(),writes=self.surface.n)

    def move(self,h,f,active,offset):
        if not offset:
            return table.action(self.base,self.arm,h,f,active)
        bank = self.base.params
        path = table.motor.path
        initial = np.r_[h['q'][:5],h['ref'][:5]]
        j,goal,clock = path.retrieve(bank,f,initial,'metric')
        velocity = bank['rate'][j]
        if active:
            pose,rate = table.control.adjustment(bank,j,f,self.arm)
            velocity = np.clip(velocity+rate,-.069,.069)
            goal = goal+pose[:5]
            clock += 60*pose[5]
        goal = goal.copy()
        goal[4] += offset
        return path.motion(goal,velocity,clock,initial[5:],bank['limits'],46),j

    def write(self,measurement,award):
        d,f,table_row = self.pending
        self.pending = None
        if self.role=='wins' and not award or self.role=='faults' and award:
            return
        if self.role not in ('reset','tool','always') and measurement is not None:
            self.surface.write(d,measurement-f)
        if self.role not in ('reset','surface','informed'):
            self.tool.observe([(table_row,award)])
