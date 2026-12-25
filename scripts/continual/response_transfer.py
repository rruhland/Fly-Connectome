"""CL1053. Transport prior movements by replacing their predictable tracking error."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from . import interleaved_play as old
from .interleaved_play import live,worker,PREFIX,game,replay

ROOT = Path('artifacts/cl1053_response_transfer')
ROLES = ('transport','raw','prediction','rotate')
LAGS = 8
PITCH = slice(1,4)


def desk(files):
    for g in range(4):
        path = ROOT.parent/'cl1052_blade_sessions'/f'part-{g}.json.gz'
        files.add(path)
        # First ten records are the active offers of the first condition.
        for r in worker._read(path)[:10]:
            q = np.array([t['encoder'] for t in r['trace']])
            issued = np.array([t['issued'][PITCH] for t in r['trace']])
            ref = np.vstack((r['prefix']['origin'][PITCH],issued[:-1]))
            yield np.deg2rad(q),np.deg2rad(ref)


def features(ref):
    delta = np.diff(ref,axis=0,prepend=ref[:1])
    hist = np.pad(delta,((LAGS-1,0),(0,0)))
    return np.lib.stride_tricks.sliding_window_view(hist,LAGS,axis=0)[:,:,::-1]


def fit(streams):
    x = np.concatenate([features(r) for q,r in streams]).reshape(-1,LAGS)
    y = np.concatenate([q-r for q,r in streams]).ravel()
    return np.linalg.lstsq(x,y,rcond=None)[0]


def change(q,r,a,b,role):
    x = features(r)
    local = q-r-x@b
    expected = r+x@a
    if role=='raw':
        return q
    if role=='prediction':
        return expected
    if role=='rotate':
        local = np.roll(local,1,axis=1)
    elif role!='transport':
        raise ValueError(role)
    return expected+local


def samples(streams,stride):
    # Pad the two unobserved columns with zeros for the existing 5-axis fitter.
    for q,r in streams:
        q,r = (np.pad(v,((0,0),(1,1))) for v in (q,r))
        u = np.diff(r,axis=0,append=r[-1:])/stride
        states = live.approach.bridge.history(q,u,r,stride)
        yield None,len(q),r,states,u


def transition(bank,prefix,role,files):
    files.update((Path(__file__),ROOT/'PROTOCOL.md',Path(live.approach.bridge.__file__)))
    original = list(desk(files))
    a,b = fit(prefix),fit(original)
    transformed = [(change(q,r,a,b,role),r) for q,r in original]
    stride = bank.stride
    moments = live.approach.bridge.fit(list(samples(transformed,stride)),stride)
    coef,g,y = bank.prior
    gram,rhs = g+moments[:,:8,:8],y+moments[:,:8,8]
    updated = live.solve(gram,rhs)
    bank.prior = updated,gram,rhs
    n = sum(3*max(0,len(q)-h) for q,_ in original for h in range(1,len(gram)+1))
    return dict(n=n,table=a.tolist(),desk=b.tolist(),drift=float(np.linalg.norm(updated[:4]-coef[:4])))


class Rally(old.Baseline):
    def __init__(self,role,train,files):
        super().__init__('carry',train,files)
        self.condition = role
        self.files = files
        self.games = 0
        self.results = []

    def point(self):
        super().point()
        if self.games<=PREFIX:
            self.results.append([])

    def step(self,receipt,x,q,ref):
        if self.games<=PREFIX:
            self.results[-1].append((q[PITCH].copy(),ref[PITCH].copy()))
        return super().step(receipt,x,q,ref)

    def begin(self,sign):
        super().begin(sign)
        if self.games==PREFIX:
            prefix = [np.stack(point,axis=1) for point in self.results]
            info = transition(self.player.model,prefix,self.condition,self.files)
            self.player.memory.n += info['n']
        self.games += 1


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Rally=Rally),live.context():
        (game.run if slot<4 else replay.run)(slot%4)
