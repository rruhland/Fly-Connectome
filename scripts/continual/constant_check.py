"""CL1378. Run the new motor under the original CL1368 setup."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import rebound_play as run
from . import short_follow as reference

ROOT = Path('artifacts/cl1378_constant_check')
MODES = ('carry','neutral')


@contextmanager
def original():
    with patch.multiple(run,ROOT=ROOT,MODES=MODES,Material=run.base.Ball,
                        FIRST=reference.FIRST,LEVEL=reference.LEVEL,HEIGHTS=reference.HEIGHTS,
                        ANGLES=reference.ANGLES,level=reference.level,spin=reference.spin,
                        offers=reference.offers,adjustment=lambda g,j:0.):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    run.MODE = MODES[slot//4]
    with original():
        run.path(slot%4).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(slot%4):
            run.play.generate(slot%4)
