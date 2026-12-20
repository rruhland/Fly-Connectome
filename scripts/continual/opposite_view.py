"""CL675. A registered change to both cameras, with no motion retuning."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import track_memory as memory,earth_transfer as trial
from .earth_transfer import panel,prior,stream,worker,digest,condition,omitted

ROOT = Path('artifacts/cl675_opposite_view')
SCREEN = ROOT/'screen.json'
ROLES = (*trial.ROLES,'novice','erase')
RIGS = (panel.rig.trial.rig((.41,-.355,.555),54.,(1,-2,3),(4,-3,1),1.01),panel.RIGS[1])
original = trial.build


def build(bank,view,role,make,*args):
    if role=='erase':
        return memory.build(bank,view,role,make,*args)
    if role=='novice':
        step = prior.prior.BASE(bank,view,'cold',make,*args)
        step.__self__.player.flight = stream.Clock(prior.Motion(prior.weights(),'online'),'keep')
        return step
    return original(bank,view,role,make,*args)


def run(i):
    launch = trial.center.start.run
    def start(folder,slot,rigs,conditions,roles,transform,files):
        extra = tuple(Path(m.__file__) for m in (trial,memory))
        return launch(folder,slot,rigs,conditions,roles,transform,(*files,Path(__file__),*extra))
    with patch.multiple(panel,ROOT=ROOT,SCREEN=SCREEN,RIGS=RIGS):
        if i<0:
            settings = [condition(k) for k in range(4)]
            with patch.object(panel,'condition',settings.__getitem__):
                panel.screen()
            return
        with patch.multiple(trial,ROOT=ROOT,ROLES=ROLES,build=build),patch.object(trial.center.start,'run',start):
            trial.run(i)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
