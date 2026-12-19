"""CL599. Two matched four-drop blocks without prior bouncing experience."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import side_transfer as job
from .side_transfer import runner,learned,prior,views

ROOT = Path('artifacts/cl599_update_transfer')
ROLES = ('half','static')
RIGS = (views.RigChange((-.33,-.42,.61),53.,(4,-2,2),(3,-6,4),1.05),
        views.RigChange((.45,-.39,.53),56.,(-3,4,2),(-4,5,-4),.99))


def condition(block,i):
    if block not in (0,1) or i not in range(4):
        raise ValueError((block,i))
    rig,k = divmod(i,2)
    sign = 2*k-1
    side = sign*(1-2*block)
    release = ((side*(.008,.011)[block],(-.006,.006)[rig],(.248,.264)[k^rig]),
               (-side*(.035,.043)[block],(.022,-.025)[rig],(-.016,.011)[k^block]))
    cfg = dict(damping=(1.27,.87)[block],paddle_mass=(1.205,1.16)[block],
               mass=(1.023,.975)[block],gain=(.94,.97)[block],delay_steps=(3,4)[block],
               drag=(.93,1.092)[block],friction=(.89,1.16)[block])
    return ('high','shifted')[rig],sign*(1.04,.93)[rig],(release,(cfg,2))


def run(i):
    for block in range(2):
        folder = ROOT/str(block)
        folder.mkdir(exist_ok=True)
        with patch.object(runner,'condition',lambda k:condition(block,k)),patch.object(learned.source.prior,'RIGS',RIGS):
            runner.run(i,folder,ROLES,job.transform,(Path(__file__),ROOT/'PROTOCOL.md')+tuple(
                Path(m.__file__) for m in (job,job.job,job.experiment,views,job.source,learned)))


if __name__=='__main__':
    run(int(sys.argv[1]))
