"""CL314. Reference feedback toward intervals that keep practiced goals accessible."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import unassisted as game,unassisted_replay as replay
from .unassisted import digest,_read,_write

ROOT = Path('artifacts/cl314_reach_reserve')
ROLES = ('interval','hold','ready')


class Reserve:
    def __init__(self,bank):
        won = np.flatnonzero(bank['won'])
        _,idx = np.unique(bank['source'][won],return_index=True)
        practice = won[idx]
        self.goals = bank['goal'][practice]
        self.widths = bank['t'][practice,None]*2.6

    def add(self,aim,ticks):
        self.goals = np.vstack((self.goals,aim))
        self.widths = np.vstack((self.widths,2.6*max(0.,ticks)/60.))

    def correction(self,ref):
        error = self.goals-ref
        return (error-np.clip(error,-self.widths,self.widths)).mean(axis=0)


class Rally(game.Rally):
    def __init__(self,arm,online,role):
        assert online and role in ROLES
        super().__init__(arm,online)
        self.role = role
        self.reserve = Reserve(self.player.bank.params)

    def point(self):
        super().point()
        self.initial = None
        self.struck = False

    def step(self,receipt,x,q,ref):
        if self.initial is None:
            self.initial = ref[:5].copy()
        before = len(self.requests)
        cmd = super().step(receipt,x,q,ref)
        if len(self.requests)>before:
            self.reserve.add(self.player.aim,self.player.clock)
            self.struck = True
        if self.waiting and self.struck and self.role!='hold':
            stride = self.player.bank.limits[0,:5]
            gap = self.initial-ref[:5] if self.role=='ready' else self.reserve.correction(ref[:5])
            return np.clip(gap/stride,-.8,.8)
        return cmd


def source(panel):
    return game.capture.live.ROOT/f'panel-{panel}/case-1/frozen/direct/protocol.json'


@contextmanager
def context(role):
    root = ROOT/role
    def build(arm,online):
        return Rally(arm,online,role)
    def save(path,info):
        info['role'] = role
        info['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        info['pins'][str(ROOT/'PROTOCOL.md')] = digest(ROOT/'PROTOCOL.md')
        info['pins'].pop(str(root/'PROTOCOL.md'),None)
        _write(path,info)
    def hash_file(path):
        if Path(path)==root/'PROTOCOL.md':
            return digest(ROOT/'PROTOCOL.md')
        return digest(path)
    with patch.multiple(game,ROOT=root,source=source,Rally=build,_write=save,digest=hash_file), \
         patch.multiple(replay,ROOT=root,_write=save):
        yield


def run(stage,index):
    role = ROLES[index//2]
    slot = index%2
    if stage not in ('live','replay'):
        raise ValueError(stage)
    with context(role):
        game.ROOT.mkdir(parents=True,exist_ok=True)
        if stage=='live':
            game.run(slot)
        else:
            replay.run(slot)


if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
