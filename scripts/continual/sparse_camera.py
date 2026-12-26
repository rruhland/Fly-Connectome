"""CL1421. Isolate slow active capture and log all wrist detections."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import as_placed as base, host_delivery as host, camera_delivery as clocks
from . import exposure_play as archive

ROOT = Path('artifacts/cl1421_sparse_camera')
MODE = 'vision'


@contextmanager
def capture(log,slow):
    class Images(host.Images):
        def __init__(self,rig,sensor,seed,model):
            super().__init__(rig,sensor,seed,model)
            if slow:
                self.draws[0] = clocks.LongInterval()
                if (seed-base.FIRST)//9 in (1,3):
                    self.draws[1] = clocks.LongInterval()
            raw = self.streams[1].track.locate
            events = []
            log.append(dict(seed=seed,events=events))
            def record(t,image):
                ball = raw(t,image)
                events.append(dict(stamp=t,ball=ball))
                return ball
            self.streams[1].track.locate = record
    with patch.object(host,'Images',Images):
        yield


@contextmanager
def condition(mode):
    assert mode==MODE
    with base.condition(mode) as player,patch.object(player,'ROOT',ROOT/mode):
        yield player


if __name__=='__main__':
    g = int(sys.argv[1])
    log = []
    with condition(MODE) as run,capture(log,True):
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
        assert [r['seed'] for r in log]==list(range(base.FIRST+9*g,base.FIRST+9*g+9))
        archive.save(ROOT/f'wrist-{g}.json.gz',log)
