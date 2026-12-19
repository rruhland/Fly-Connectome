"""CL630. Cross the starting joint inverse and vertical ball association."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import drop_feedback as previous
from .drop_feedback import start,trial,RIGS,condition
from .unmasked_axis import learned,source

ROOT = Path('artifacts/cl630_drop_components')
ROLES = ('half','empty','shuffle','both','static','assisted')


def transform(survey,role,make,*args):
    if role not in ROLES:
        raise ValueError(role)
    mode = {'shuffle':'half','both':'empty'}.get(role,role)
    step = trial.transform(survey,mode,make,*args)
    if role in ('shuffle','both'):
        with np.load(source.split.DATA) as z:
            slope = learned.fit(z,'shuffled')
        player = step.__self__.player
        player.effect[0,0] = player.slope = slope
    return step


def run(i):
    sys.setrecursionlimit(6000)
    deps = (Path(__file__),ROOT/'PROTOCOL.md',source.split.DATA,*(Path(m.__file__) for m in
        (learned,source,previous,trial,trial.panel.job.source.assisted)))
    with patch.object(start,'Range',trial.camera):
        start.run(ROOT,i,RIGS,condition,ROLES,transform,deps)


if __name__=='__main__':
    run(int(sys.argv[1]))
