"""CL647. Carry exactly the same learned arm statistics through two skills."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import shared_moments as drop,shared_moments_score as audit,follow_games as live
from .follow_games import game,replay,digest
from .shared_moments import worker

ROOT = Path('artifacts/cl647_interleaved_play')
CONTROL = live.ROOT/'carry/live-0.json.gz'
ROLES = tuple(f'drop{k}' for k in range(4))
PREFIX = 2
Baseline = live.Rally


def warm(files):
    files.update((Path(__file__),Path(live.__file__),Path(drop.__file__),Path(drop.table.__file__),
                  Path(live.prior.__file__),Path(live.base.__file__),CONTROL,*live.prior.WARM))
    d = worker._read(CONTROL)
    assert all(digest(k)==v for k,v in d['pins'].items())
    a = Baseline('carry',live.base.fit.load(files),files)
    # CL641 disables the inherited episode tape, retaining n as a label counter.
    a.player.memory.read = lambda key:np.zeros((46,5))
    for i,g in enumerate(d['games'][:PREFIX]):
        a.begin((-1,1)[i%2])
        for p in g['points']:
            a.point()
            for (receipt,x,q,r),u in zip(p['obs'],p['actions'],strict=True):
                cmd = a.step(receipt,x,np.array(q),np.array(r))
                np.testing.assert_array_equal(u,np.r_[cmd,0.])
        assert a.requests==g['requests'] and a.player.memory.n==g['history']
    return a.player.model


def first(i):
    initial = drop.prior_map
    def training(files):
        initial(files)
        return warm(files)
    with patch.multiple(drop,ROOT=ROOT,ROLES=('carry',),prior_map=training):
        drop.run(i)


def transition(bank,i,files):
    files.update((Path(__file__),Path(drop.__file__),Path(audit.__file__),CONTROL))
    with patch.object(audit,'ROOT',ROOT):
        return audit.replay(i,'carry',bank,files)


class Rally(Baseline):
    def __init__(self,role,train,files):
        super().__init__('carry',train,files)
        self.index = ROLES.index(role)
        self.files = files
        self.games = 0

    def begin(self,sign):
        super().begin(sign)
        if self.games==PREFIX:
            bank = self.player.model
            state,_,_ = transition(bank,self.index,self.files)
            bank.prior = state.full(),state.gram,state.rhs
            self.player.memory.n += state.n
        self.games += 1


def play(slot):
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Rally=Rally),live.context():
        (game.run if slot<4 else replay.run)(slot%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    k = int(sys.argv[1])
    first(k) if k<4 else play(k-4)
