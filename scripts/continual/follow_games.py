"""CL641. Refit the practiced inverse from every new arm observation."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
import numpy as np
from . import fresh_groups as panel, follow_motion as approach
from .fresh_groups import fresh,game,base,replay,digest
from .fresh_revision import prior

ROOT = Path('artifacts/cl641_follow_games')
ROLES = ('carry','reset','frozen','cold')
N = 8


def solve(gram,rhs):
    return np.linalg.solve(gram,rhs[...,None])[...,0]


class Player(prior.Player):
    def __init__(self,role,train,files):
        super().__init__('frozen',train)
        del self.keys,self.values
        self.role = role
        self.model = approach.Learned(files,self.bank.limits[:,:5])
        self.seed = self.model.prior
        if role=='cold':
            reg = np.diag([2.,8.,8.,8.,16.,16.,32.,32.])/560
            g = np.tile(reg,(len(self.seed[0]),1,1))
            self.seed = solve(g,g[:,:,0]),g,g[:,:,0]
        self.reset()

    def reset(self):
        self.model.prior = self.seed
        self.memory.n = 0

    def direct(self,k):
        self.actor = self.model.actors(k)[1 if self.role=='frozen' else 2]
        return np.zeros((46,5))

    def command(self,x,q,ref):
        j = len(self.track)
        self.track.append(x)
        if j>=46 or (x is not None and x[4]>.85):
            self.track.extend([None]*max(0,46-len(self.track)))
            return np.zeros(5)
        u = self.actor(j,np.array(q[:5]),np.array(ref[:5]))
        if j and self.role!='frozen':
            self.memory.n += j*5
            self.model.prior = self.actor.coef,self.actor.gram,self.actor.rhs
        return u

    def cue(self,h,sign):
        if self.memory.n:
            _,gram,rhs = self.model.prior
            self.model.prior = solve(gram,rhs),gram,rhs
        super().cue(h,sign)


class Rally(prior.Rally):
    def __init__(self,role,train,files):
        self.player = Player(role,train,files)

    def begin(self,sign):
        super().begin(sign)
        if self.player.role=='reset':
            self.player.reset()


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    agent = game.player(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==N
    for i,g in enumerate(data['games']):
        agent.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck,i,k)
            assert p['card']==card and p['shot']==shot
            agent.point()
            ref = np.array(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                cmd = agent.step(receipt,x,np.array(q),ref)
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.n


@contextmanager
def context():
    write,deck_for = base._write,game.deck_for
    files = {Path(__file__),Path(approach.__file__),Path(panel.__file__)}
    def subset(sources):
        d = deck_for(sources)
        return dict(d,assessment=d['assessment'][:N])
    def save(path,d):
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    def build(role,train):
        return Rally(role,train,files)
    with patch.multiple(fresh,ROOT=ROOT,ROLES=ROLES,ALLOCATION=panel.ALLOCATION,build=build),patch.object(
            base,'_write',save),patch.object(game,'deck_for',subset),patch.object(replay,'check',check),fresh.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot<4 else replay.run)(slot%4)
