"""CL591. Use the gravity-axis readout immediately with each new drop."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import gravity_axis as learned, split_transfer as assisted
from .gravity_axis import source,runner,prior,reference

ROOT = Path('artifacts/cl591_first_response')
ROLES = ('aligned','success','empty','shuffled','assisted','fixed','frozen','mistakes')


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    rig,k = divmod(i,2)
    sign = (1-2*k)*(1-2*rig)
    release = ((sign*.007,(-.003,.005)[rig],(.243,.263)[k]),
               (-sign*.032,(.016,-.017)[rig],(.012,-.014)[k]))
    cfg = dict(damping=(1.38,.79)[k],paddle_mass=(1.197,1.156)[rig],mass=(1.012,.981)[rig],
               gain=(.956,.931)[rig],delay_steps=(2,4)[rig],drag=(.922,1.048)[rig],friction=(.95,1.17)[rig])
    return ('high','shifted')[rig],sign*(1.12,.98)[rig],(release,(cfg,2))


def transform(survey,role,make,*args):
    if role=='aligned':
        return runner.hold.transform(survey,role,make,*args)
    if role=='assisted':
        return assisted.transform(role,make,*args)
    if role=='fixed':
        step = prior.transform(survey,'online',make,*args)
        reference.drive.install(step.__self__.player,.1)
        return step
    return learned.build(survey,role,make,*args)


if __name__=='__main__':
    with patch.object(runner,'condition',condition):
        runner.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),Path(learned.__file__),
            Path(assisted.__file__),Path(reference.__file__),Path(reference.drive.__file__)))
