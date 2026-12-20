"""CL680. Balance the number and source games of successes and errors."""
from copy import copy
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import practice_weight as earlier, fresh_motion as independent
from .practice_weight import source,warm,worker,digest,FIXTURES,prior

ROOT = Path('artifacts/cl680_outcome_reuse')
ROLES = ('success','miss','last','fault','pooled')
CONTROL = independent.ROOT/'carry/live-3.json.gz'


def masks(scores):
    successful = [j<n for n in scores for j in range(n+1)]
    last = [j==n-1 for n in scores for j in range(n+1)]
    fault = [n>0 and j==n for n in scores for j in range(n+1)]
    y = np.array(successful)
    return dict(success=y,miss=~y,last=np.array(last),fault=np.array(fault),pooled=np.ones_like(y))


def checkpoints(files):
    files.update((Path(__file__),Path(source.__file__),Path(earlier.__file__),earlier.ROOT/'results.json',
                 independent.ROOT/'results.json',earlier.ARCHIVE/'results.json',warm.CONTROL,CONTROL))
    train = worker._read(CONTROL)['games'][:8]
    assert all(g['complete'] and len(g['requests'])==g['returns']+1 for g in train)
    def ids(games):
        return {p['card']['id'] for g in games for p in g['points']}
    assert ids(train).isdisjoint(ids(worker._read(warm.CONTROL)['games']))
    masks_by_role = masks([g['returns'] for g in train])
    assert [int(x.sum()) for x in masks_by_role.values()]==[14,8,7,7,22]
    snapshots = []
    player = warm.live.Player
    direct = player.direct
    def observe(self,k):
        snapshots.append(tuple(x.copy() for x in self.model.prior[1:]))
        return direct(self,k)
    with patch.object(player,'direct',observe),patch.multiple(warm,PREFIX=8,CONTROL=CONTROL):
        final = warm.warm(files)
    assert len(snapshots)==22
    snapshots.append(final.prior[1:])
    base = snapshots[0]
    dg,db = [np.diff(np.stack(values),axis=0) for values in zip(*snapshots,strict=True)]
    banks = {}
    for k,mask in masks_by_role.items():
        g,b = base[0]+dg[mask].mean(0),base[1]+db[mask].mean(0)
        m = copy(final)
        m.prior = warm.live.solve(g,b),g,b
        banks[k] = m
    return banks


def run(i):
    with patch.multiple(source,ROOT=ROOT,ROLES=ROLES,checkpoints=checkpoints):
        source.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
