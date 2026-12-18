"""CL580. Recheck the simple fixed-effort comparator with independent changes."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import inverse_mix as mix
from .inverse_mix import runner,drive,base,source,prior

ROOT = Path('artifacts/cl580_fixed_retest')
ROLES = ('fixed','frozen','empty','aligned','delayed')


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    rig,k = divmod(i,2)
    side = (1-2*k)*(-1 if rig else 1)
    release = ((side*.006,(-.004,.004)[rig],(.256,.246)[rig]),
               (-side*.028,(.018,-.014)[rig],(.019,-.012)[k]))
    cfg = dict(damping=(.74,1.46)[k],paddle_mass=(1.168,1.182)[rig],mass=(1.018,.992)[rig],
               gain=(.943,.974)[rig],delay_steps=(4,3)[rig],drag=(1.035,.964)[rig],friction=(1.09,.92)[rig])
    return ('high','shifted')[rig],side*(.89,1.01)[rig],(release,(cfg,2))


def transform(survey,role,make,*args):
    if role=='aligned':
        return runner.hold.transform(survey,role,make,*args)
    if role=='delayed':
        return base.transform(survey,role,make,*args)
    if role not in ROLES:
        raise ValueError(role)
    return mix.transform(survey,role,make,*args)


if __name__=='__main__':
    with patch.object(runner,'condition',condition):
        runner.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),Path(mix.__file__),Path(drive.__file__)))
