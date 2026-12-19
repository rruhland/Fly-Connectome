"""CL598. New two-camera timing trials from table experience only."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import side_retest as job, drop_views as views
from .side_retest import runner,source,experiment,learned,prior

ROOT = Path('artifacts/cl598_side_transfer')
ROLES = ('aligned','half','static','success','empty')
RIGS = (views.RigChange((-.40,-.35,.56),57.,(3,-3,1),(4,-5,3),1.02),
        views.RigChange((.37,-.32,.65),51.,(-4,3,2),(-5,4,-3),.965))


def condition(i):
    if i not in range(4):
        raise ValueError(i)
    rig,k = divmod(i,2)
    sign = (2*k-1)*(1-2*rig)
    release = ((sign*.01,(-.007,.008)[rig],(.252,.259)[k]),
               (-sign*.039,(.024,-.026)[rig],(-.018,.015)[k]))
    cfg = dict(damping=(.84,1.34)[k^rig],paddle_mass=(1.147,1.225)[rig],mass=(.97,1.025)[rig],
               gain=(.923,.963)[rig],delay_steps=(4,2)[rig],drag=(1.085,.945)[rig],friction=(1.13,.86)[rig])
    return ('high','shifted')[rig],sign*(.96,1.08)[rig],(release,(cfg,2))


def transform(survey,role,make,*args):
    if role in ('aligned','success'):
        return source.transform(survey,role,make,*args)
    if role=='empty':
        step = job.transform(survey,'half',make,*args)
        p = step.__self__.player
        p.model = prior.study.snapshot.achieved_motion.Policy(p.stride)
        return step
    return job.transform(survey,role,make,*args)


if __name__=='__main__':
    with patch.object(runner,'condition',condition),patch.object(learned.source.prior,'RIGS',RIGS):
        runner.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),)+tuple(
            Path(m.__file__) for m in (job,experiment,views,source,learned)))
