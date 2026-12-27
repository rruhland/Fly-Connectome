"""CL1831. Narrow only the side observation that supplies flight velocity."""
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import packet_access as audit, time_play as active, repeat_land_score as base
from .time_play import player, trial, old

ROOT = Path('artifacts/cl1831_flight_narrow')
FIRST = audit.ROOT/'results.json.gz'
SECOND = active.previous.FIT
PANELS = ('1813','1824')
ORIGINAL = audit.measured_gap.Gap.position


def position(self,view,wrist,now,active):
    ball = view['ball']
    if ball and not audit.usable(ball,self.lock):
        self.previous = self.anchor = None
        self.gaps = 0
        return
    return ORIGINAL(self,view,wrist,now,active)


def rows():
    data = json.loads(gzip.decompress(FIRST.read_bytes()))
    assert data['advance']
    return [(p,i) for p in PANELS for i,r in enumerate(data['groups'][p])
            if any(t['ratio'] is not None and not t['ok'] for t in r['rows'])]


def folder(p,i):
    return ROOT/p/str(i//24)


def key(p,i):
    return i%24 if p=='1813' else i


@contextmanager
def reference(p,i):
    if p=='1813':
        with base.config(i,'active',base.folder(i)):
            yield
    else:
        with active.config(i,'landing',active.previous.weights()):
            yield


@contextmanager
def config(p,i):
    # Use the original CL1774 rate law. CL1824 landing adds exactly zero.
    with (reference(p,i),patch.object(trial,'ROOT',folder(p,i)),
          patch.object(old,'ROOT',folder(p,i)),
          patch.object(trial,'JS',player.JS),
          patch.object(trial,'policy',lambda:np.array(
              dict(w=json.loads(player.FIT.read_bytes())['w'],erase=False),dtype=object))):
        yield


def inputs():
    return [ROOT/'PROTOCOL.md',Path(__file__),FIRST,Path(audit.__file__),Path(base.__file__),
            Path(audit.measured_gap.__file__),*base.study.inputs(),*active.inputs()]


def run(p,i,pins):
    with config(p,i),patch.object(audit.measured_gap.Gap,'position',position):
        j = key(p,i)
        trial.ROOT.mkdir(parents=True,exist_ok=True)
        if not (trial.ROOT/f'cost-active-{j}.json').exists():
            trial.generate(j,'active',pins)


if __name__=='__main__':
    pins = old.src.pins(inputs())
    for p,i in rows()[slice(*map(int,sys.argv[1:]))]:
        run(p,i,pins)
