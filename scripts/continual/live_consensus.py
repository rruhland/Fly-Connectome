"""CL384. Continuous joint consensus from distinct acquired examples."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import center_panel as game,center_panel_replay as replay,long_attribution as robust
from . import motor_neighborhood as ensemble
from .center_panel import digest,_read,_write

ROOT = Path('artifacts/cl384_live_consensus')
ROLES = ('frozen','empirical','robust')
policy = game.game.policy


class Player(game.game.live.Player):
    def __init__(self,arm,role):
        super().__init__(arm)
        self.shift = ensemble.job.load_shift()
        if role=='frozen':
            self.memory = policy.Stream('reset')
        elif role=='robust':
            self.memory = robust.Robust()

    def cue(self,h,sign):
        self.f,self.d = policy.table.forecast(self.bank,h)
        _,self.theta = self.memory.read(self.f,self.d)
        record = dict(sign=sign,estimate=self.theta.tolist())
        self.ids,self.goals = ensemble.requests(self.bank,self.arm,self.shift,h,record)
        self.clock = float(np.median([v[2] for v in self.goals]))
        self.nominal = np.tile(h['ref'][:5],(len(self.goals),1))
        self.servo = policy.servo.Servo('fixed',self.bank.limits)
        self.track = []
        self.observed = False

    def command(self,x,q,reference):
        tick = len(self.track)
        self.track.append(x)
        if not self.observed:
            sample = game.game.motor.cam.measurement(self.track)
            if sample is not None:
                assert tick==sample[0]
                self.memory.write(self.f,self.d,sample[1],None)
                self.observed = True
        if tick>=46:
            return np.zeros(5)
        stride,lo,hi = self.bank.limits[:,:5]
        u = np.zeros_like(self.nominal)
        for j,(aim,rate,clock) in enumerate(self.goals):
            if tick<np.ceil(clock+2):
                u[j] = self.servo.step(q[:5],self.nominal[j],aim,rate,clock-tick)[0]
        self.nominal = np.clip(self.nominal+stride*u,lo,hi)
        return np.median(u,axis=0)


def player(arm,role):
    assert role in ROLES
    agent = game.source.Rally(arm,False)
    agent.player = Player(arm,role)
    return agent


@contextmanager
def context():
    def save(path,d):
        for f in (Path(__file__),Path(game.__file__),Path(ensemble.__file__),Path(robust.__file__),
                  Path(ensemble.forecast.__file__),Path(ensemble.job.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with (patch.multiple(game,ROOT=ROOT,ROLES=ROLES,player=player,_write=save),
          patch.multiple(replay,ROOT=ROOT,ROLES=ROLES)):
        yield


if __name__=='__main__':
    s = int(sys.argv[1])
    with context():
        (game.run if s<4 else replay.run)(s%4)
