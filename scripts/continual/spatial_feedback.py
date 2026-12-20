"""CL650. Self-supervise mid-approach adjustments using future public images."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import moving_forecast as short
from .moving_forecast import live,game,replay,optics,redirect

ROOT = Path('artifacts/cl650_spatial_feedback')
ROLES = ('calibrated','full','reset','reverse')


class Calibration:
    def __init__(self):
        self.cross = np.zeros(2)
        self.norm = np.full(2,.01**2)
        self.n = 0

    def read(self):
        return np.clip(self.cross/self.norm,0.,1.5)

    def update(self,dx,dy):
        self.cross += dx*dy
        self.norm += dx*dx
        self.n += 1


class Rise:
    def __init__(self):
        self.falling = False
        self.n = 0

    def observe(self,x):
        if x is None or x[4]>=-.85:
            return False
        self.falling |= x[5]<-.2
        if self.n or self.falling and x[5]>.2:
            self.n += 1
        return self.n==5 and x[1]>-1.34


class Player(short.Player):
    def __init__(self,role,train,files):
        super().__init__('twice',train,files)
        self.spatial = role
        self.fit = Calibration()

    def cue(self,h,sign):
        super().cue(h,sign)
        self.rise = Rise()
        self.dx = None

    def command(self,x,q,ref):
        j = len(self.track)
        if self.entry['length']>4 and self.rise.observe(x) and j<self.actor.end:
            self.dx = optics.cam.flight(x,True)[0][:2]-self.f[:2]
            gain = {'full':np.ones(2),'reverse':-np.ones(2)}.get(self.spatial,self.fit.read())
            self.entry['spatial'] = dict(tick=j,dx=self.dx.tolist(),gain=gain.tolist(),n=self.fit.n)
            if np.any(self.dx*gain):
                k = self.key.copy()
                k[:2] += gain*self.dx
                redirect(self.actor,self.model.actors(k)[2],j)
        u = super().command(x,q,ref)
        if self.dx is not None:
            late = optics.cam.measurement(self.track)
            if late is not None:
                assert late[0]==j and j>self.entry['spatial']['tick']
                dy = late[1][:2]-self.f[:2]
                self.entry['spatial'].update(at=j,dy=dy.tolist())
                if self.spatial in ('calibrated','reset'):
                    self.fit.update(self.dx,dy)
                self.dx = None
        return u


class Rally(short.Rally):
    def __init__(self,role,train,files):
        files.update(Path(m.__file__) for m in (short,live,optics,optics.cam,optics.flight))
        files.update((Path(__file__),ROOT/'PROTOCOL.md'))
        self.player = Player(role,train,files)

    def begin(self,sign):
        super().begin(sign)
        if self.player.spatial=='reset':
            self.player.fit = Calibration()


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    k = int(sys.argv[1])
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Rally=Rally),live.context():
        (game.run if k<4 else replay.run)(k%4)
