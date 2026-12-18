"""CL573. Independent physical conditions for one-shot averaging."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import loss_context as control
from .loss_context import setup,prior,source

ROOT = Path('artifacts/cl573_loss_retest')
ROLES = ('aligned','half','table','reverse','frozen')


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    h,k = divmod(i,2)
    side = (2*k-1)*(-1 if h else 1)
    release = ((side*.005,(-.003,.003)[h],(.249,.257)[h]),(-side*.022,(.013,-.016)[h],(-.015,.022)[k]))
    params = dict(damping=(.69,1.53)[k],paddle_mass=(1.114,1.245)[h],mass=(.984,1.028)[h],
                  gain=(.951,.963)[h],delay_steps=(3,2)[h],drag=(1.064,.937)[h],friction=(1.18,.89)[h])
    return ('high','shifted')[h],side*(1.03,.87)[h],(release,(params,2))


def blend(role,e0,obs,_):
    alpha = dict(table=0.,reverse=-.5,half=.5)[role]
    return float(np.clip(e0+alpha*(obs-e0),.45,1.)),alpha


class Actor(control.Context):
    def step(self,x,q):
        with patch.object(control,'blend',blend):
            return super().step(x,q)


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    if role=='aligned':
        return setup.hold.transform(survey,role,make,*args)
    step = prior.transform(survey,'frozen' if role=='frozen' else 'online',make,*args)
    return Actor(step,'table' if role=='frozen' else role).step


def run(i):
    with patch.object(setup,'condition',condition):
        setup.run(i,ROOT,ROLES,transform,(Path(__file__),Path(control.__file__)))


if __name__=='__main__':
    run(int(sys.argv[1]))
