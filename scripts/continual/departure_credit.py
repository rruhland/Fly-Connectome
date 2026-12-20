"""CL660. Acquire a common movement direction and learn when to express it."""
from pathlib import Path
from statistics import quantiles
import sys
from unittest.mock import patch
import numpy as np
from . import effect_modes as effects,velocity_lessons as prior,available_cue as guard
from .velocity_lessons import history,_read,digest
from .follow_games import game,replay
from . import follow_games as live

ROOT = Path('artifacts/cl660_departure_credit')
ROLES = ('online','restart','reverse','full')


def learn(a):
    delta = np.subtract(a[:,1:effects.K+1].astype(float),a[:,effects.K+1:])
    v = delta.mean(axis=0)
    if not np.linalg.norm(v):
        raise ValueError('No measured difference')
    return v/np.linalg.norm(v)


def training(files):
    src,vis = effects.ROOT/'results.json',history.ROOT/'results.json'
    files.update((src,vis))
    d,v = _read(src),_read(vis)
    assert all(digest(k)==w for g in (d,v) for k,w in g['pins'].items())
    a = np.array([r['awards'][1:] for r in d['rows']])
    cutoff = quantiles([sum(s['velocity'][1:]) for r in v['rows'] for s in r['samples']
                        if s['won'] and s['velocity'] is not None],n=10)[0]
    return learn(a[:,:,0]),cutoff


def teach(amount,cutoff,speed,won):
    if speed is None:
        return None
    return amount if won else min(1.,amount+max(0.,cutoff-speed))


class Memory:
    def __init__(self):
        self.keys,self.values = [],[]

    def read(self,key):
        if not self.keys:
            return 0.
        w = prior.similarity(np.array(self.keys),key)
        return float(w@self.values/(1.+w.sum()))

    def write(self,key,y):
        if y is not None:
            self.keys.append(key.copy())
            self.values.append(y)


class Player(live.Player):
    def __init__(self,mode,train,files):
        from scripts.experimental import tt1065_rotary_transfer as body
        super().__init__('frozen',train,files)
        self.mode = mode
        self.experience = Memory()
        self.model = effects.Readout(files,self.bank.limits[:,:5])
        self.direction,self.cutoff = training(files)
        self.arm,self.shift = body.Arm(),history.job.load_shift()
        reader = history.public
        files.update((Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,history.job.forecast.optics.gap.DATA))
        files.update(Path(m.__file__) for m in (effects,prior,live,reader,reader.optical,reader.optical.sensor,
                                    history,history.job,body,guard,guard.cam,guard.cue))

    def direct(self,k):
        self.history = []
        self.amount = 1. if self.mode=='full' else self.experience.read(k)
        gain = -self.amount if self.mode=='reverse' else self.amount
        ticks,base,dx = self.model.effects_for(k)
        shift = np.einsum('i,itdj->tdj',gain*self.direction,dx)
        self.actor = effects.Follow(self.model.stride,self.model.prior[0],base+shift,ticks)
        self.lesson = dict(amount=self.amount,n=len(self.experience.keys))
        return np.zeros((46,5))

    def command(self,x,q,ref):
        if len(self.history)<50:
            self.history.append((False,x,q[:5].copy(),ref[:5].copy()))
        return super().command(x,q,ref)

    def resolve(self,won):
        if self.waiting is not None:
            v = history.public.measure(self.arm,self.shift,self.history)
            speed = None if v is None else float(v[1]+v[2])
            y = teach(self.amount,self.cutoff,speed,won)
            if self.mode!='full':
                self.experience.write(self.key,y)
            self.lesson.update(speed=speed,won=bool(won),target=y)
        super().resolve(won)


class Rally(live.Rally):
    def __init__(self,role,train,files):
        self.player = Player(role,train,files)

    def begin(self,sign):
        super().begin(sign)
        if self.player.mode=='restart':
            self.player.experience = Memory()

    def step(self,receipt,x,q,ref):
        n = len(self.requests)
        cmd = super().step(receipt,x,q,ref)
        if n<len(self.requests):
            self.requests[-1]['lesson'] = self.player.lesson
        return cmd


def check(arm,data,deck,ready):
    from scripts.experimental import tt462_streak_witness as feed
    assert data['feeds_sha256']==digest(feed.motor.G.FEEDS)
    agent = game.player(arm,data['role'])
    stride,lo,hi = agent.player.bank.limits[:,:5]
    assert len(data['games'])==live.N
    records = []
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
        records.append(agent.requests)
        assert g['history']==agent.player.memory.n
    # Each terminal miss is consumed on the following begin, so compare
    # the completed ledgers after that feedback has been reissued.
    assert records==[g['requests'] for g in data['games']]


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    k = int(sys.argv[1])
    with patch.object(guard.cue,'eligible',guard.available),patch.multiple(
            live,ROOT=ROOT,ROLES=ROLES,Rally=Rally),live.context():
        if k<4:
            game.run(k)
        else:
            with patch.object(replay,'check',check):
                replay.run(k%4)
