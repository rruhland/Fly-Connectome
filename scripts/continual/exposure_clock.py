"""CL516. Isolate the difference between exposure and internal receipt."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import scatter,diagonal,visible_returns

ROOT = Path('artifacts/cl516_exposure_clock')


class Exposure:
    def __init__(self,flight):
        self.flight = flight

    def update(self,tick,x,plane):
        if x is None:
            return None
        if tick<3 or not tick%2:
            raise ValueError('Unexpected packet schedule')
        return self.flight.update(tick-3,x,plane)


def transform(role,make,*args):
    assert role=='online'
    step = make(role,*args)
    player = step.__self__.player
    player.flight = Exposure(player.flight)
    return step


if __name__=='__main__':
    with patch.object(scatter,'condition',diagonal.condition):
        scatter.run(int(sys.argv[1]),ROOT,('online',),transform,(Path(__file__),
                    Path(diagonal.__file__),Path(visible_returns.__file__)))
