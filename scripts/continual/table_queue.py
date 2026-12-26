"""CL1472. Independent FIFOs around CL909 in closed-loop native table play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import intercept_games as prior
from .intercept_games import game,replay,base

ROOT = Path('artifacts/cl1472_table_queue')
DELAYS = dict(native=(0,0),camera=(2,0),actuation=(0,2),combined=(2,2))
N = 6
Original = prior.Rally


class Delivery:
    """Transport only. Neither hidden queue length is passed to the learner."""
    def __init__(self,vision,actuation):
        if not all(isinstance(k,int) and k>=0 for k in (vision,actuation)):
            raise ValueError('Nonnegative tick counts required')
        self.vision,self.actuation = vision,actuation
        self.clear()

    def clear(self):
        self.images = [(None,None)]*self.vision
        self.commands = [(None,np.zeros(5))]*self.actuation
        self.tick = 0
        self.accepted = None

    def observe(self,x):
        self.images.append((self.tick,x))
        return self.images.pop(0)

    def issue(self,cmd):
        cmd = np.asarray(cmd,float)
        if cmd.shape!=(5,) or not np.isfinite(cmd).all() or abs(cmd).max()>.8:
            raise ValueError('Invalid command')
        self.commands.append((self.tick,cmd.copy()))
        self.tick += 1
        self.accepted,out = self.commands.pop(0)
        return out


class Queued(Original):
    def __init__(self,role,earlier,bank):
        super().__init__('carry',earlier,bank)
        self.channel = Delivery(*DELAYS[role])

    def point(self):
        super().point()
        self.channel.clear()
        self.target = None

    def on_read(self,t,stamp,accepted,q,applied):
        pass

    def step(self,receipt,x,q,ref):
        stamp,packet = self.channel.observe(x)
        if self.target is None:
            self.target = ref[:5].copy()
        self.on_read(self.channel.tick,stamp,self.channel.accepted,q[:5],ref[:5])
        cmd = super().step(receipt,packet,q,self.target)
        stride,lo,hi = self.player.bank.limits[:,:5]
        self.target = np.clip(self.target+stride*cmd,lo,hi)
        return self.channel.issue(cmd)


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==prior.digest(feed.motor.G.FEEDS)
    agent = game.player(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==N
    if data['role']=='native':
        compare = Original('carry',base.fit.load(set()),agent.player.acquired)
    else:
        compare = None
    lag,delay = DELAYS[data['role']]
    for i,g in enumerate(data['games']):
        for instance in (agent,compare):
            if instance is not None:
                instance.begin((-1,1)[i%2])
        for k,p in enumerate(g['points']):
            card,shot = feed.required_serve(deck,i,k)
            assert p['card']==card and p['shot']==shot
            agent.point()
            if compare:
                compare.point()
            ref = np.asarray(ready[:5])
            paid = {e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1}
            pending = []
            for j,((receipt,x,q,r),u) in enumerate(zip(p['obs'],p['actions'],strict=True)):
                assert receipt==(j in paid)
                np.testing.assert_array_equal(ref,r)
                cmd = agent.step(receipt,x,np.array(q),ref)
                if compare:
                    np.testing.assert_array_equal(cmd,compare.step(receipt,x,np.array(q),ref))
                if agent.active and not agent.recovering and len(agent.player.track):
                    assert agent.player.track[-1]==(p['obs'][j-lag][1] if j>=lag else None)
                pending.append(agent.channel.commands[-1][1].copy() if delay else cmd.copy())
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                np.testing.assert_array_equal(cmd,pending[j-delay] if j>=delay else np.zeros(5))
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.n
        if compare:
            assert compare.requests==agent.requests


@contextmanager
def context(controller=Queued,extra=()):
    write,deck_for = base._write,game.deck_for
    def subset(files):
        deck = deck_for(files)
        return dict(deck,assessment=deck['assessment'][:N])
    def save(path,data):
        for f in (Path(__file__),*extra):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = prior.digest(f)
        write(path,data)
    with (patch.multiple(prior,ROOT=ROOT,ROLES=tuple(DELAYS),Rally=controller),
          patch.object(game,'deck_for',subset),patch.object(base,'_write',save),
          patch.object(replay,'check',check),prior.context()):
        yield


def run(slot,controller=Queued,extra=()):
    sys.setrecursionlimit(6000)
    assert len(DELAYS)==4
    with context(controller,extra):
        (game.run if slot<4 else replay.run)(slot%4)


if __name__=='__main__':
    run(int(sys.argv[1]))
