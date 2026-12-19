"""CL596. Retest unchanged extra feedback and a separate table fault association."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import damping_cross as panel, drift_echo as experiment
from .drift_echo import runner,learned,source,prior

ROOT = Path('artifacts/cl596_side_retest')
ROLES = ('half','static','faults')


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    if role=='faults':
        step = learned.build(survey,'success',make,*args)
        with np.load(learned.source.split.DATA) as z:
            step.__self__.player.effect[1] = learned.source.reflex.fit(z,'faults')[1]
        return step
    step = experiment.transform(survey,'half',make,*args)
    step.__self__.player.learn = role!='static'
    return step


if __name__=='__main__':
    with patch.object(runner,'condition',panel.condition):
        runner.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),)+tuple(
            Path(m.__file__) for m in (panel,experiment,learned,source)))
