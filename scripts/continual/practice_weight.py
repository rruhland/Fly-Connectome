"""CL678. Isolate weight and outcome of table updates at fixed behavior."""
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import game_transfer as source
from .game_transfer import warm,worker,digest,FIXTURES,prior

ROOT = Path('artifacts/cl678_practice_weight')
ARCHIVE = source.ROOT
ROLES = ('counted','equal','success','miss')


def blend(practice,increments,won,role):
    selected = {'counted':np.ones_like(won),'equal':np.ones_like(won),'success':won,'miss':~won}[role]
    scale = 560 if role=='counted' else int(selected.sum())
    return practice+increments[selected].sum(axis=0)/scale


def checkpoints(files):
    files.update((Path(__file__),Path(source.__file__),ARCHIVE/'results.json'))
    snapshots = []
    player = warm.live.Player
    direct = player.direct
    def observe(self,k):
        snapshots.append(tuple(x.copy() for x in self.model.prior[1:]))
        return direct(self,k)
    with patch.object(player,'direct',observe),patch.object(warm,'PREFIX',8):
        final = warm.warm(files)
    runs = worker._read(warm.CONTROL)['games']
    won = np.array([i<g['returns'] for g in runs for i in range(len(g['requests']))])
    assert len(snapshots)==len(won)==28 and won.sum()==20
    snapshots.append(final.prior[1:])
    limbs = []
    for values in zip(*snapshots,strict=True):
        increments = np.diff(np.stack(values),axis=0)
        np.testing.assert_allclose(values[0]+increments.sum(0),values[-1],atol=1.e-11,rtol=1.e-12)
        limbs.append([blend(values[0],increments,won,k) for k in ROLES])
    out = {}
    for role,(g,b) in zip(ROLES,zip(*limbs,strict=True),strict=True):
        m = copy(final)
        m.prior = warm.live.solve(g,b),g,b
        out[role] = m
    return out


def run(i):
    with patch.multiple(source,ROOT=ROOT,ROLES=ROLES,checkpoints=checkpoints):
        source.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
