"""CL999. Associate observed appearances with measured outcomes only."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import session_play as play

ROOT = Path('artifacts/cl999_retrieve_view')
ROLES = ('nearest','recent','farthest')
Original = play.Calibration


class Memory(Original):
    def __init__(self,role):
        super().__init__(role)
        self.entries = []

    def read(self,x):
        valid = []
        for i,(old,y) in enumerate(self.entries):
            if not old or not x or y is None:
                continue
            d = np.subtract(x,old)
            if play.pivot.fit.probability(self.model,d)>=.5:
                distance = float(d@self.model['local']['precision']@d)
                valid.append((distance,i,y+float(d@self.model['slope'])))
        if not valid:
            return dict(estimate=0.,source=None)
        if self.role=='nearest':
            chosen = min(valid)
        elif self.role=='farthest':
            chosen = max(valid)
        else:
            assert self.role=='recent'
            chosen = valid[-1]
        return dict(estimate=chosen[2],source=chosen[1])

    def update(self,x,cue,lesson,origin):
        y = lesson['adjusted']
        self.entries.append((x,None if y is None else y-sum(origin)))


def path(g):
    return ROOT/f'part-{g}.json.gz'


if __name__=='__main__':
    with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory):
        play.generate(int(sys.argv[1]))
