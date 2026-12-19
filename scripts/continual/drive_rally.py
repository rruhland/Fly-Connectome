"""CL620. Continuous hidden drive changes in complete games."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import rolling_mode as baseline, drive_filter as motor
from .rolling_mode import fresh,job,base,game,replay,digest,_read,_write

ROOT = Path('artifacts/cl620_drive_rally')
ROLES = ('carry','reset','unchanged','informed')
LEVELS = (.69,1.31,1.)
ORDER = (0,0,1,1,2,2,0,1)
N = len(ORDER)


def setting(index,tick):
    return LEVELS[(ORDER[index]+tick//98)%3]


class Observer:
    """Update command response and an internal target from encoder observations."""
    def __init__(self,limits):
        self.stride,self.lo,self.hi = limits[:,:5]
        self.initial = motor.prior()
        self.weight = self.initial.copy()

    def start(self,ready):
        self.refs = np.tile(ready,(len(motor.GRID),1))
        self.weight = .8*self.weight+.2*self.initial
        self.last = None

    def action(self,q,desired,intended):
        now = motor.encoder(q[:5])
        if self.last is not None:
            pred = np.clip(self.refs-self.last,-.045,.045)
            error = (now-self.last-pred)/.006
            score = -np.log1p(error**2).sum(1)
            self.weight *= np.exp(score-score.max())
            self.weight /= self.weight.sum()
        self.last = now
        gain = float(motor.GRID[self.weight.argmax()])
        center = self.weight@self.refs
        sent = np.clip((intended+(desired-center)/self.stride)/gain,-.8,.8)
        if np.any(np.abs(sent)>1.e-6):
            incoming = .02*self.initial
            self.weight = .98*self.weight+incoming
            self.refs += (incoming/self.weight)[:,None]*(center-self.refs)
        delivered = np.clip(motor.GRID[:,None]*sent,-.8,.8)
        self.refs = np.clip(self.refs+self.stride*delivered,self.lo,self.hi)
        return sent,gain,center


class Policy:
    def __init__(self,role,train):
        self.role = role
        self.skill = job.Rally('online',train)
        self.obs = Observer(self.skill.player.bank.limits)

    def begin(self,sign):
        self.skill.begin(sign)
        if self.role=='reset':
            self.obs.weight = self.obs.initial.copy()

    def point(self,ready):
        self.skill.point()
        self.obs.start(ready)
        self.desired = ready.copy()
        self.known = ready.copy()

    def step(self,receipt,x,q,known_gain=None):
        u = self.skill.step(receipt,x,q,self.desired)
        stride,lo,hi = self.obs.stride,self.obs.lo,self.obs.hi
        if self.role=='informed':
            sent = np.clip((u+(self.desired-self.known)/stride)/known_gain,-.8,.8)
            estimate,center = known_gain,self.known
            self.known = np.clip(self.known+stride*np.clip(known_gain*sent,-.8,.8),lo,hi)
        elif self.role=='unchanged':
            sent,estimate,center = u,1.,self.desired
        else:
            assert known_gain is None
            sent,estimate,center = self.obs.action(q,self.desired,u)
        self.desired = np.clip(self.desired+stride*u,lo,hi)
        return sent,estimate,center


class Harness:
    """Only the harness and informed comparator have access to actual gain."""
    def __init__(self,role,train):
        self.policy = Policy(role,train)
        self.player = self.policy.skill.player
        self.i = -1
        self.traces = []

    def begin(self,sign):
        self.i += 1
        self.tick = 0
        self.policy.begin(sign)
        self.requests = self.policy.skill.requests
        self.traces.append([])

    def point(self):
        self.start = True
        self.traces[-1].append([])

    def step(self,receipt,x,q,ref):
        if self.start:
            self.policy.point(ref[:5].copy())
            self.start = False
        gain = setting(self.i,self.tick)
        supplied = gain if self.policy.role=='informed' else None
        sent,estimate,center = self.policy.step(receipt,x,q,supplied)
        self.traces[-1][-1].append([gain,estimate,sent.tolist(),center.tolist(),self.policy.skill.recovering])
        assert np.max(np.abs(sent))<=.8
        self.tick += 1
        return np.clip(sent*gain,-.8,.8)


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
                # Replay with no applied reference available after initial home.
                cmd = agent.step(receipt,x,np.array(q),ref if j==0 else None)
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
                ref = np.clip(ref+stride*cmd,lo,hi)
        assert g['requests']==agent.requests and g['history']==agent.player.memory.memory.n
    assert data['traces']==agent.traces


@contextmanager
def context():
    write = base._write
    deck_for = game.deck_for
    agents = []
    def build(role,train):
        agents.append(Harness(role,train))
        return agents[-1]
    def subset(files):
        d = deck_for(files)
        return dict(d,assessment=d['assessment'][:N])
    def save(path,d):
        agent, = agents
        d['traces'] = agent.traces
        for f in (Path(__file__),Path(motor.__file__),Path(baseline.__file__)):
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,d)
    with patch.multiple(fresh,ROOT=ROOT,ROLES=ROLES,ALLOCATION=baseline.ALLOCATION,build=build),patch.object(
            base,'_write',save),patch.object(game,'deck_for',subset),patch.object(replay,'check',check),fresh.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.run if slot<4 else replay.run)(slot%4)
