"""CL649. Revise the remaining arm effects when fresh visual information arrives."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import follow_games as live, packet_revision as optics
from .follow_games import game,replay,digest

ROOT = Path('artifacts/cl649_moving_forecast')
ROLES = ('single','twice','learned','static')


def innovation(a,b,j):
    with patch.object(optics,'K',j):
        delta,w = optics.change(a,b)
    return w*delta


def redirect(actor,new,j):
    """Change only future targets. Preserve local observations, writes and commands."""
    while new.t<=j:
        new.t,new.code = next(new.next)
    actor.t,actor.code,actor.next,actor.end = new.t,new.code,new.next,new.end
    actor.target = actor.initial+actor.stride*actor.code[0]
    if hasattr(actor,'next_tick'):
        actor.next_tick = new.next_tick


class Player(live.Player):
    def __init__(self,mode,train,files):
        super().__init__('frozen' if mode=='static' else 'carry',train,files)
        self.mode = mode
        self.gains = {j:optics.Gain() for j in (2,4)}
        for g in self.gains.values():
            g.cross = 1.
        self.seen = 0

    def cue(self,h,sign):
        super().cue(h,sign)
        self.entry = dict(length=self.inward,seen=self.seen,changes=[])
        self.evidence = {}

    def command(self,x,q,ref):
        j = len(self.track)
        if j in self.gains and (j==4 or self.mode!='single'):
            d = innovation(self.track[0],x,j)
            self.evidence[j] = d
            gain = self.gains[j].read()
            k = np.r_[self.f+gain*d,self.key[-1]]
            t = round(k[2]*60)
            if self.entry['length']<=4 and j<t<=45 and np.any(gain*d):
                redirect(self.actor,self.model.actors(k)[1 if self.mode=='static' else 2],j)
                self.entry['changes'].append(dict(tick=j,gain=gain,key=k.tolist()))
        cmd = super().command(x,q,ref)
        if self.mode=='learned' and self.evidence and 'at' not in self.entry:
            crossing = optics.cam.measurement(self.track)
            if crossing is not None:
                assert crossing[0]==j
                for k,d in self.evidence.items():
                    self.gains[k].update(d,crossing[1]-self.f)
                self.seen += 1
                self.entry['at'] = j
        return cmd


class Rally(live.Rally):
    def __init__(self,role,train,files):
        files.update(Path(m.__file__) for m in (live,optics,optics.cam,optics.flight))
        files.update((Path(__file__),ROOT/'PROTOCOL.md'))
        self.player = Player(role,train,files)

    def point(self):
        self.player.inward = 0
        super().point()

    def step(self,receipt,x,q,ref):
        p = self.player
        p.inward = p.inward+1 if x is not None and x[4]<-.85 else 0
        n = len(self.requests)
        u = super().step(receipt,x,q,ref)
        if len(self.requests)>n:
            self.requests[-1]['optics'] = p.entry
        return u


def run(slot):
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Rally=Rally),live.context():
        (game.run if slot<4 else replay.run)(slot%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
