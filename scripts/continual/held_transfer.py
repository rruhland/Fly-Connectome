"""CL683. Test outcome selection beyond the releases that suggested it."""
from copy import copy
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import outcome_reuse as repeat
from .outcome_reuse import earlier,warm,worker,digest,prior
from .game_transfer import left,right

ROOT = Path('artifacts/cl683_held_transfer')
SOURCES = ('first','second')
KINDS = ('success','pooled','sample')
ROLES = ('aligned','practice','frozen','novice',*(s+'_'+k for s in SOURCES for k in KINDS))


def condition(i):
    tag,angle,(_,(_,lag)) = left.panel.condition(i)
    s = 1 if i in (0,2) else -1
    j,k = divmod(i,2)
    release = ((-.006*s,(.003,-.005)[j],(.278,.249,.264,.287)[i]),
               (s*(.035,.054)[j],(-.024,.017)[k],(.011,-.017)[j]))
    cfg = dict(paddle_mass=(1.18,1.25)[k],mass=(1.037,.979)[j],drag=(.93,1.08)[j^k],
               gain=(.94,.923)[k],friction=(.89,1.11)[j],damping=(1.14,.915)[j^k],delay_steps=(4,3)[j])
    return tag,angle,(release,(cfg,lag))


def masks(scores,seed):
    v = repeat.masks(scores)
    idx = np.random.default_rng(seed).choice(len(v['success']),sum(scores),replace=False)
    sample = np.zeros_like(v['success'])
    sample[idx] = True
    return dict(success=v['success'],pooled=v['pooled'],sample=sample)


def checkpoints(files):
    files.update(Path(m.__file__) for m in (left,right,right.source,prior,repeat,earlier,warm))
    files.update((Path(__file__),earlier.ROOT/'results.json',repeat.ROOT/'results.json',ROOT/'PROTOCOL.md'))
    banks,selection = {},{}
    for i,control in enumerate((warm.CONTROL,repeat.CONTROL)):
        src = SOURCES[i]
        snap = []
        direct = warm.live.Player.direct
        def capture(self,k):
            snap.append(tuple(x.copy() for x in self.model.prior[1:]))
            return direct(self,k)
        with patch.object(warm.live.Player,'direct',capture),patch.multiple(warm,PREFIX=8,CONTROL=control):
            final = warm.warm(files)
        scores = [g['returns'] for g in worker._read(control)['games'][:8]]
        assert len(snap)==sum(scores)+8
        snap.append(final.prior[1:])
        dg,db = [np.diff(np.stack(x),axis=0) for x in zip(*snap,strict=True)]
        if i==0:
            with patch.object(warm,'PREFIX',0):
                banks['practice'] = warm.warm(files)
        for a,b in zip(snap[0],banks['practice'].prior[1:],strict=True):
            np.testing.assert_array_equal(a,b)
        for key,mask in masks(scores,6830+i).items():
            role = src+'_'+key
            selection[role] = np.flatnonzero(mask).tolist()
            g,b = snap[0][0]+dg[mask].mean(0),snap[0][1]+db[mask].mean(0)
            bank = copy(final)
            bank.prior = warm.live.solve(g,b),g,b
            banks[role] = bank
    return banks,selection


def build(banks,view,role,make,*args):
    if role in ('aligned','novice','frozen'):
        return right.build(banks['practice'],view,role,make,*args)
    return prior.build(banks[role],view,'online',make,*args)


def run(i):
    files = set()
    banks,_ = checkpoints(files)
    launch = left.center.start.run
    def start(root,i,rigs,cond,roles,transform,deps):
        return launch(root,i,rigs,condition,roles,transform,(*deps,*files))
    def make(_,view,k,fn,*args):
        return build(banks,view,k,fn,*args)
    with patch.object(left.center.start,'run',start):
        if i%2:
            with patch.object(right,'ROOT',ROOT),patch.multiple(right.source,ROLES=ROLES,build=make):
                right.run(i)
        else:
            with patch.multiple(left,ROOT=ROOT,ROLES=ROLES,build=make):
                left.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
