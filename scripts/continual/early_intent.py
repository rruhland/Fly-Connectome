"""CL398. Distill delayed motor requests into an earlier joint policy online."""
from pathlib import Path
import numpy as np
from . import fast_consensus as fast
from .live_consensus import game,replay,ROOT as PRIOR,digest,_read,_write

ROOT = Path('artifacts/cl398_anticipation')
ROLES = ('learn','mean','last')
FROZEN = PRIOR/'frozen'/'live-0.json.gz'


def features(x,goal):
    if x is None or not (.15<x[1]<=.85 and x[4]<-.85):
        return None
    return np.r_[1.,goal,(np.asarray(x)-[0,.8,1.25,0,-4,0])/[.35,.25,.2,1.,1.5,1.5]]


class Teacher:
    def __init__(self):
        self.gram = np.eye(8)
        self.cross = np.zeros((8,5))
        self.last = np.zeros(5)
        self.n = 0

    def read(self,f):
        learn = f@np.linalg.solve(self.gram,self.cross)
        mean = self.cross[0]/(1+self.n)
        return np.clip(np.stack([learn,mean,self.last]),-.8,.8)

    def observe(self,f,y):
        self.gram += np.outer(f,f)
        self.cross += np.outer(f,y)
        self.last = y.copy()
        self.n += 1


class Rally(game.source.Rally):
    def __init__(self,arm,role):
        super().__init__(arm,False)
        self.player = fast.Player(arm,'frozen')
        self.policy = Teacher()
        self.role = role

    def point(self):
        super().point()
        self.packet = None

    def step(self,receipt,x,q,ref):
        j = len(self.requests)
        tick = self.phase
        u = super().step(receipt,x,q,ref)
        if self.waiting and self.packet is None:
            f = features(x,self.sign)
            if f is not None:
                self.packet = tick,f,self.policy.read(f)
        if len(self.requests)>j:
            if self.packet is not None:
                first,f,pred = self.packet
                stride = self.player.bank.limits[0,:5]
                duration = self.player.clock+tick-first
                y = (np.median(self.player.aim,axis=0)-self.initial)/stride/max(1.,duration)
                self.requests[-1].update(lesson=dict(tick=first,n=self.policy.n,x=f.tolist(),
                    target=y.tolist(),prediction=pred.tolist(),active=bool(j and self.role in ROLES)))
                self.policy.observe(f,y)
            self.packet = None
        if self.waiting and self.packet is not None and j and self.role in ROLES:
            return self.packet[2][ROLES.index(self.role)].copy()
        return u


def errors(samples):
    y = np.array([r['target'] for r in samples])
    p = np.array([r['prediction'] for r in samples])
    return {k:float(np.mean((v-y)**2)) for k,v in
            zip((*ROLES,'zero'),[*p.transpose(1,0,2),np.zeros_like(y)],strict=True)}


def screen():
    from scripts.experimental import tt1065_rotary_transfer as body
    agent = Rally(body.Arm(),'wait')
    data = _read(FROZEN)
    assert all(digest(k)==v for k,v in data['pins'].items())
    results = [[],[]]
    for i,g in enumerate(data['games']):
        agent.begin((-1,1)[i%2])
        for p in g['points']:
            agent.point()
            for (receipt,x,q,ref),action in zip(p['obs'],p['actions'],strict=True):
                u = agent.step(receipt,x,np.asarray(q),np.asarray(ref))
                np.testing.assert_array_equal(action,np.r_[u,0.])
        assert len(agent.requests)==len(g['requests'])
        results[i//12].extend(r['lesson'] for r in agent.requests[1:] if 'lesson' in r)
    groups = [dict(n=len(v),error=errors(v)) for v in results]
    return dict(groups=groups,passed=all(g['error']['learn']<min(g['error'][k] for k in ('mean','last','zero'))
            for g in groups),pins={str(p.resolve().relative_to(Path.cwd())):digest(p)
            for p in [FROZEN,ROOT/'PROTOCOL.md',Path(__file__),Path(fast.__file__),Path(game.source.__file__)]})


if __name__=='__main__':
    d = screen()
    print(d['groups'],d['passed'])
    _write(ROOT/'screen.json',d)
