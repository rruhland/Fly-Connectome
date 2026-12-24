"""CL756. Test bounded and unbounded motion at the same releases."""
from pathlib import Path
import sys
from . import lift_interval as panel

ROOT=Path('artifacts/cl756_bounded_response')
ROLES=('online','frozen','broken')
N,LAST,conditions=panel.N,panel.LAST,panel.conditions
SCRIPT='bounded_start'

if __name__=='__main__':
    panel.run(int(sys.argv[1]),sys.modules[__name__])
