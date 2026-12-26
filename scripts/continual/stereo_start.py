"""CL1424. Combine both stationary views for the first paddle estimate."""
from contextlib import contextmanager,nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import two_stills as views,sparse_camera as slow,as_placed as base

ROOT = Path('artifacts/cl1424_stereo_start')
MODEL = views.ROOT/'results.json'
MODES = ('usual','slow')


@contextmanager
def condition(mode):
    assert mode in MODES
    policy = json.loads(MODEL.read_text())
    assert policy['gate']
    with base.condition('vision') as run:
        original = run.setup
        @contextmanager
        def setup(g):
            with original(g):
                raw = views.camera_carry.WRIST
                external = []
                def observe(w,sensor,seed):
                    if not external:
                        external.append(views.pose(views.still(w,sensor,seed)))
                    return raw(w,sensor,seed)
                estimate = views.fit.estimate
                def both(model,x):
                    if x and external[0]:
                        return estimate(policy['models']['both'],x+external[0])
                    return estimate(model,x)
                class Paired(run.play.Calibration):
                    def read(self,x):
                        if self.initial is None:
                            x['external'] = external[0]
                        return super().read(x)
                with (patch.object(views.camera_carry,'WRIST',observe),
                      patch.object(run.play,'Calibration',Paired),patch.object(views.fit,'estimate',both)):
                    yield
        with (patch.multiple(run,ROOT=ROOT/mode/'vision',setup=setup),
              slow.capture([],True) if mode=='slow' else nullcontext()):
            yield run


if __name__=='__main__':
    k = int(sys.argv[1])
    g = k%4
    with condition(MODES[k//4]) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)
