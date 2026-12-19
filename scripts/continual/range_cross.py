"""CL603. Independent first observations on changed gripper and fixed optics."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import range_memory as start
from .range_memory import panel

ROOT = Path('artifacts/cl603_range_cross')
ROLES = ('aligned','raw','half','static','empty','assisted')
rig = panel.views.RigChange
RIGS = (rig((.405,-.43,.56),54.,(-4,3,3),(-5,6,-3),.975),
        rig((-.41,-.36,.59),55.,(2,-3,4),(-3,5,2),1.01))
Range = start.Range


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    side,k = divmod(i,2)
    sign = (2*k-1)*(1-2*side)
    release = ((sign*(.009,.012)[side],(.006,-.008)[k],(.255,.261)[k^side]),
               (-sign*(.044,.041)[side],(-.025,.032)[k],(-.008,.013)[side]))
    cfg = dict(damping=(.82,1.29)[k],paddle_mass=(1.18,1.215)[side],mass=(.983,1.03)[k^side],
               gain=(.947,.962)[side],delay_steps=(3,4)[k^side],drag=(.96,1.08)[k],friction=(1.125,.94)[side])
    return ('high','shifted')[side],sign*(.92,1.08)[k],(release,(cfg,2))


def camera(role):
    memory = Range('project')
    memory.active = role!='raw'
    return memory


def transform(survey,role,make,*args):
    if role=='assisted':
        return panel.job.source.transform(survey,role,make,*args)
    return panel.job.transform(survey,'half' if role=='raw' else role,make,*args)


if __name__=='__main__':
    with patch.object(start,'Range',camera):
        start.run(ROOT,int(sys.argv[1]),RIGS,condition,ROLES,transform,
                  (Path(__file__),Path(panel.job.source.assisted.__file__)))
