"""CL759. Fresh matched offers without earlier bounce experience."""
from pathlib import Path
import sys
from . import lift_interval as panel

ROOT=Path('artifacts/cl759_tool_prior')
ROLES=('drift','mean','fresh','online','broken')
N,LAST=12,60
SCRIPT='tool_prior'


def conditions(n,flex):
    return dict(panel.conditions(n,flex),seed=75901+n)


if __name__=='__main__':
    panel.run(int(sys.argv[1]),sys.modules[__name__])
