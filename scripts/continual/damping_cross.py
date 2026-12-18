"""CL593. Fully cross damping against the CL591 starting configurations."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import unmasked_axis as source
from .unmasked_axis import runner,learned,prior

ROOT = Path('artifacts/cl593_damping_cross')
ROLES = ('success','empty')


def condition(i):
    rig,roll,(release,(cfg,lag)) = source.condition(i)
    other = source.condition(i^1)[2][1][0]
    return rig,roll,(release,(dict(cfg,damping=other['damping']),lag))


if __name__=='__main__':
    with patch.object(runner,'condition',condition):
        runner.run(int(sys.argv[1]),ROOT,ROLES,source.transform,(Path(__file__),
                   Path(source.__file__),Path(learned.__file__)))
