"""CL508. Diagonal release and initial vertical motion."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import scatter

ROOT = Path('artifacts/cl508_diagonal')
ROLES = ('online','frozen','cold','hold')
original = scatter.condition


def condition(slot):
    _,physics = original(slot)
    x,y = [(.020,.020),(-.020,.020),(.020,-.020),(-.020,-.020)][slot%4]
    return ((x,y,.25),(2*x,2*y,-.05)),physics


if __name__=='__main__':
    with patch.object(scatter,'condition',condition):
        scatter.run(int(sys.argv[1]),ROOT,ROLES,extra=(Path(__file__),))
