"""CL682. Read the inverse from experience grouped by public outcomes."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import follow_games as live

ROOT = Path('artifacts/cl682_outcome_motor')
ROLES = ('carry','reset','pooled','miss')


class Groups:
    def __init__(self,prior):
        self.prior = prior
        self.sums = [np.zeros((2,*x.shape)) for x in prior[1:]]
        self.count = np.zeros(2,int)

    def add(self,before,after,won):
        k = int(won)
        self.count[k] += 1
        for total,a,b in zip(self.sums,before[1:],after[1:],strict=True):
            total[k] += b-a

    def read(self,role):
        idx = {'carry':[1],'reset':[1],'miss':[0],'pooled':[0,1]}[role]
        n = self.count[idx].sum()
        if not n:
            return self.prior
        g,b = [x+y[idx].sum(axis=0)/n for x,y in zip(self.prior[1:],self.sums,strict=True)]
        return live.solve(g,b),g,b


class Player(live.Player):
    def __init__(self,role,train,files):
        files.update((Path(__file__),Path(live.__file__),ROOT/'PROTOCOL.md'))
        super().__init__(role,train,files)

    def reset(self):
        super().reset()
        self.groups = Groups(self.seed)
        self.previous_prior = None
        self.award = None

    def resolve(self,won):
        if self.waiting is not None:
            assert self.award is None
            self.award = bool(won)
        super().resolve(won)

    def cue(self,h,sign):
        if self.previous_prior is not None:
            assert self.award is not None
            self.groups.add(self.previous_prior,self.model.prior,self.award)
        self.award = None
        self.previous_prior = self.model.prior = self.groups.read(self.role)
        super().cue(h,sign)


class Rally(live.Rally):
    def step(self,receipt,x,q,ref):
        before = len(self.requests)
        cmd = super().step(receipt,x,q,ref)
        if len(self.requests)>before:
            self.requests[-1]['resolved'] = self.player.groups.count.tolist()
        return cmd


def run(slot):
    with patch.multiple(live,ROOT=ROOT,ROLES=ROLES,Player=Player,Rally=Rally),live.context():
        (live.game.run if slot<4 else live.replay.run)(slot%4)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
