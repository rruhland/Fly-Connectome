"""CL431. Anticipate only motion likely to have started during image delivery."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import anticipatory_path as path,shared_frames as previous
from .shared_frames import play,game,replay,skill,audit,digest,_read,_write

ROOT = Path('artifacts/cl431_phase_preview')


class Preview:
    def __init__(self,ref,limits):
        self.start = ref[:5].copy()
        self.limits = limits
        self.sent = np.zeros(5)
        self.index = 0

    def step(self,ref,u,clock,age,remaining,revise=True):
        i = self.index
        self.index += 1
        if i>=len(u):
            return np.zeros(5)
        if revise or self.age!=age:
            self.age = age
            offset = max(age-i-remaining,-.58*clock)
            self.v = skill.timing.repay(u,clock,offset)
            self.error = -self.sent
            if i:
                self.error += skill.interface.quantize(self.start,self.limits,self.v[:i]).sum(0)
        cmd,_ = skill.interface.issue(self.v[i]+.25*self.error,ref[:5],self.limits)
        self.sent += cmd
        self.error *= .75
        return cmd


class Player(play.Player):
    def cue(self,h,sign):
        super().cue(h,sign)
        self.before = self.preview
        self.preview = None
        self.arrived = False

    def command(self,x,q,ref):
        if self.before is None:
            return super().command(x,q,ref)
        p = self.before
        # Recompute with age minus the prefix length, held at the observed cue.
        if not self.arrived:
            self.last = p.index
        cmd = p.step(ref,self.move.u,self.clock,self.delay.age,self.last-p.index,not self.arrived)
        self.arrived = True
        return cmd

    def forecast(self,x,ref,sign):
        age = self.delay.age
        if self.preview is None and (age==0 or x is None or x[4]>=-2.8 or x[1]>.85):
            return
        item = path.anticipate(self.bank.observer,x,None)
        if item is None:
            if self.preview is not None:
                self.preview.index += 1
                return np.zeros(5)
            return
        query = item[0]
        if self.preview is None:
            if query[6]>age+.5:
                return
            self.preview = Preview(ref,self.bank.limits)
        f = query[:6].copy()
        f[2] = max(f[2],.18)
        u = path.motor.recall(*self.train,np.r_[f,sign],'small')
        return self.preview.step(ref,u,60*f[2],age,query[6])


class Rally(previous.prior.Rally):
    def point(self):
        super().point()
        self.player.preview = None

    def control(self,receipt,x,q,ref,rays):
        count = len(self.requests)
        cmd = super().control(receipt,x,q,ref,rays)
        if len(self.requests)>count:
            p = self.player
            self.requests[-1]['lead'] = p.last if p.before is not None else 0
        if self.waiting:
            early = self.player.forecast(x,ref,self.sign)
            if early is not None:
                return early
        return cmd


@contextmanager
def context():
    files = {Path(__file__),Path(path.__file__),Path(path.cam.__file__),Path(path.motor.__file__),
             previous.ROOT/'results.json',path_result}
    def save(p,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(p,d)
    with (patch.multiple(previous,ROOT=ROOT,_write=save),previous.context(),
          patch.multiple(play,Player=Player,Rally=Rally)):
        yield


path_result = Path('artifacts/cl430_anticipatory_path/results.json')

if __name__=='__main__':
    sys.setrecursionlimit(6000)
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)
