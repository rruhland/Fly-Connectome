"""CL269. Predict when a demonstrated return risks falling short."""
from math import sqrt
import numpy as np
from . import pose_recall as motion

ROLES = ('linear','global','frozen','cold','wins','faults','physical','binary','original','always')


def reach(point,v):
    _,y,z = point
    vx,vy,vz = v
    dt = 1/120
    for _ in range(240):
        c = .13*sqrt(vx*vx+vy*vy+vz*vz)
        if z+dt*vz<=.78 and vz<0:
            return float(y+vy*max(0.,(.78-z)/vz))
        y,z = y+vy*dt,z+vz*dt
        vx,vy,vz = vx*(1-dt*c),vy*(1-dt*c),vz*(1-dt*c)-dt*9.81
    raise ValueError('flight outside time window')


def cue(bank,f,h):
    initial = np.r_[h['q'][:5],h['ref'][:5]]
    j,goal,tick = motion.retrieve(bank,f,initial,'metric')
    x,v,_ = motion.project(f,bank['x'][j:j+1,1])
    dv = v[0]-bank['v'][j]
    n = bank['normal'][j]
    # CL241's orientation correction cancels first-order tangential change.
    exit_v = bank['v'][j]+(bank['impulse'][j]-.935*(n@dv))*n
    estimated = reach(x[0],exit_v)
    travel = np.max(np.abs(goal-initial[:5]))/max(.05,tick/60)
    features = np.r_[1.,(exit_v-[0.,3.,2.])/[1.,1.,2.],(x[0]-[0.,-1.55,1.1])/[.25,.12,.2],
                   (n-[0.,.9,.35])/.2,dv,(tick-26)/6,travel/3]
    return j,x[0],estimated,features


class Memory:
    def __init__(self,role):
        self.role = role
        self.a = np.eye(15)*6.
        self.a[0,0] = 1.
        self.b = np.zeros(15)
        self.n = 0

    def record(self,x,estimate,actual,legal):
        if actual is None or (self.role=='wins' and not legal) or (self.role=='faults' and legal):
            return
        value = float(not legal) if self.role=='binary' else np.clip(actual-estimate,-1.,1.)
        self.a += np.outer(x,x)
        self.b += x*value
        self.n += 1

    def choose(self,x,estimate):
        if self.role in ('original','always'):
            return self.role=='always',None
        offset = float(x@np.linalg.solve(self.a,self.b))
        if self.role=='binary':
            return offset>.5,None
        if self.role=='global':
            offset = self.b[0]/self.a[0,0]
        if self.role=='physical':
            offset = 0.
        z = estimate+offset
        return bool(z<.15),float(z)
