"""Keep TT783 assignment path available within the TT786 locked-clock context."""
from unittest.mock import patch

from . import tt791_revisit as R

if __name__=='__main__':
    original = R.X.PLAN
    with R.M.context(),patch.object(R.X,'PLAN',original):
        R.run(1)
