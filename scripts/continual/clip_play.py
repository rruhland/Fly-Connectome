"""CL1251. Initialize the active learner from a passive camera estimate."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import compact_transfer as prior,clip_transfer
from .compact_transfer import play,player,desk,changing_clock,camera_carry,HEIGHTS,LEVEL,level
from .optical_recall_kernel import Recall

ROOT = Path('artifacts/cl1251_clip_play')
ROLES = ('both','online','clip')
SOURCE = clip_transfer.ROOT/'results.json'


def path(g):
    return ROOT/f'part-{g}.json.gz'


@contextmanager
def setup(g):
    estimate = json.loads(SOURCE.read_text())['clips'][g]
    class Memory(prior.Calibration):
        def __init__(self,role):
            super().__init__('reference')
            assert self.method_law=='shared' and self.predict()==clip_transfer.PRIOR
            self.method_law = 'shared' if role=='clip' else 'recall'
            if role!='online':
                self.response_law = Recall(estimate,.02)
    with prior.setup(g),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory):
        yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
