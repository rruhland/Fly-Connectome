"""CL359. Continuous rally with a single direct feedback action per approach."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import center_panel as game,contact_lead as warning
from .center_panel import center,digest,_read,_write

ROOT = Path('artifacts/cl359_live_warning')
ROLES = ('fixed','frozen','carry','latest')


def landing(packet):
    """Public depth label from a short outgoing flight, available before receipt."""
    p,v = np.array(packet[:3]),np.array(packet[3:])
    for _ in range(120):
        prev = p
        a = -.13*np.linalg.norm(v)*v-[0.,0.,9.81]
        p = prev+v/120.+.5*a/120.**2
        v += a/120.
        if p[2]<=.78 and v[2]<0:
            weight = np.clip((prev[2]-.78)/max(1.e-9,prev[2]-p[2]),0.,1.)
            return float(prev[1]+weight*(p[1]-prev[1]))
    return float(p[1])


class Depth:
    def __init__(self,role):
        assert role in ROLES
        self.role = role
        self.total = 0.
        self.count = 0

    def read(self):
        return float(.32*np.clip((3.+self.total)/(3.+self.count),0.,2.))

    def write(self,dose,depth):
        if self.role in ('fixed','frozen'):
            return
        if self.role=='latest':
            self.total,self.count = 0.,0
        self.total += float(np.clip(dose/.32+(.68-depth)/.30,-1.,3.))
        self.count += 1


class Rally(center.Rally):
    def __init__(self,arm,role):
        super().__init__(arm,role!='frozen')
        self.depth = Depth(role)

    def point(self):
        super().point()
        self.buffer = []
        self.last = None
        self.used = False
        self.pending = None

    def step(self,receipt,x,q,ref):
        count = len(self.requests)
        u = super().step(receipt,x,q,ref)
        self.buffer.append(x)
        old = self.buffer.pop(0) if len(self.buffer)>warning.AGE else None
        prev,self.last = self.last,np.array(q[:5])
        if self.pending is not None:
            request,writes = self.pending
            writes = writes+1 if old is not None and old[4]>.85 else 0
            if writes==3:
                depth = landing(old)
                self.depth.write(request['dose'],depth)
                request.update(depth=depth,written=self.phase-1,after=self.depth.read())
                self.pending = None
            else:
                self.pending = request,writes
        if len(self.requests)>count:
            self.used = False
            self.pending = None
        if not self.active or self.recovering or self.used or old is None or old[4]>=-.85:
            return u
        p = self.player
        tick = self.phase-1-self.requests[-1]['tick']
        if tick>=min(46,int(np.ceil(p.clock+2))):
            return u
        poses = p.arm.pose(np.array([prev,self.last]))
        poses[:,:3] += p.shift
        z,d = warning.geometry(np.asarray(old),poses[1],poses[0])
        if warning.alarms(z,d)[0]:
            self.used = True
            dose = self.depth.read()
            before = float(u[3])
            u[3] = np.clip(before-dose,-.8,.8)
            r = self.requests[-1]
            r.update(alert=self.phase-1,dose=dose,applied=float(before-u[3]),
                     lead=float(z[0,0]),prior=self.depth.count)
            self.pending = r,0
        return u


@contextmanager
def context():
    def save(path,d):
        for obj in (__file__,game.__file__,warning.__file__):
            f = Path(obj)
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=Rally,_write=save):
        yield


if __name__=='__main__':
    with context():
        game.run(int(sys.argv[1]))
