"""CL1426. Carry the common pitch axes into the table inverse memory."""
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import follow_games as live, hold_forecast as desk
from .follow_games import game,replay
from .reply_value import _read

ROOT = Path('artifacts/cl1426_pitch_interruption')
SOURCE = ROOT.parent/'cl1420_as_placed/vision/local/part-0.json.gz'
ROLES = ('sim_physical','sim_relative','desk_physical','desk_relative')
PREFIX = 2
H = live.approach.bridge.H
UNIT = 360/4096


def tapes(source,files):
    if source=='desk':
        saved = desk.recorded()
        files.add(Path(desk.__file__))
        evidence = {desk.SOURCE:sha256(saved.encode()).hexdigest()}
        data = [(int(i),t) for i,t in desk.read(StringIO(saved)) if 51<=int(i)<=58]
    else:
        assert source=='sim'
        files.add(SOURCE)
        data,evidence = [],{}
        for r in _read(SOURCE)[:8]:
            u0 = r['prefix']['origin'][1:4]
            rows = [t for t in r['trace'] if t['started']]
            q0 = rows[0]['encoder']
            data.append((r['seed'],[(1000*(t['i']-rows[0]['i'])/30,
                                      np.subtract(t['issued'][1:4],u0),np.subtract(t['encoder'],q0))
                                     for t in rows]))
    assert len(data)==8
    return data,evidence


def moments(tape,scale,horizons=H):
    """Sufficient statistics at completed horizons, in reference stride units."""
    t,u,q = (np.asarray(col,float) for col in zip(*tape,strict=True))
    if (len(q)<2 or q.shape!=u.shape or q.shape!=(len(q),3) or not np.isfinite([u,q]).all()
            or np.any(q[0]) or not np.isfinite(t).all() or (np.diff(t)<=0).any()
            or not np.isfinite(scale).all() or np.any(np.asarray(scale)<=0)):
        raise ValueError('Expected ordered, relative three-joint observations and a positive scale')
    u,q = u/scale,q/scale
    zero = np.zeros((1,3))
    ref = np.vstack([zero,u[:-1]])
    cmd = u-ref
    velocity = np.diff(q,axis=0,prepend=zero)
    previous = np.vstack([zero,cmd[:-1]])
    state = np.stack([q-ref,velocity,previous,np.vstack([zero,previous[:-1]])],axis=1)
    stats = np.zeros((horizons,9,9))
    count = 0
    for h in range(1,min(horizons+1,len(q))):
        mean = (ref[h:]-ref[:-h])/h
        rows = np.concatenate([mean[:,None],state[h:,:3],state[:-h],cmd[:-h,None]],axis=1)
        vals = rows.transpose(0,2,1).reshape(-1,9)
        stats[h-1] = vals.T@vals
        count += len(vals)
    return stats,count


def update(bank,role,data):
    scale = np.rad2deg(bank.stride[1:4]) if role.endswith('_physical') else UNIT*8/.8
    _,gram,rhs = bank.prior
    stats,count = zip(*(moments(t,scale) for _,t in data),strict=True)
    change = np.sum(stats,axis=0)
    gram = gram+change[:,:8,:8]
    rhs = rhs+change[:,:8,8]
    bank.prior = live.solve(gram,rhs),gram,rhs
    return sum(count)


class Rally(live.Rally):
    def __init__(self,role,train,files):
        super().__init__('carry',train,files)
        files.add(Path(__file__))
        self.role = role
        self.data,_ = tapes(role.split('_')[0],files)
        self.games = 0

    def begin(self,sign):
        super().begin(sign)
        if self.games==PREFIX:
            self.player.memory.n += update(self.player.model,self.role,self.data)
        self.games += 1


def run(k):
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Rally=Rally),live.context():
        (game.run if k<4 else replay.run)(k%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
