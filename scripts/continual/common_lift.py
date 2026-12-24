"""CL761. Compare the table histories simultaneously to using only their mean."""
from pathlib import Path
import sys
from . import tool_prior as old

ROOT=Path('artifacts/cl761_common_lift')
ROLES=('gradual','cap','full')
N,LAST,conditions=old.N,old.LAST,old.conditions
SCRIPT='common_lift'

if __name__=='__main__':
    old.panel.run(int(sys.argv[1]),sys.modules[__name__])
