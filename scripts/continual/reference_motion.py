"""CL769. New lower-rebound offers with fixed cameras and matched starts."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import sensor_switch as study

ROOT=Path('artifacts/cl769_reference_motion')
SCRIPT='reference_motion'
N,LAST=8,59
ROLES=('gradual','finite','contract')


def conditions(n,flex):
    return dict(study.change.study.conditions(n,flex),seed=76901+n)


if __name__=='__main__':
    with patch.object(study.play.desk,'World',study.change.law(.70)):
        study.change.panel.run(int(sys.argv[1]),sys.modules[__name__])
