"""CL1106. Use ball and face marks already available at each write."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

from . import tilt_remainder as prev,turn_clock as clock
from .tilt_remainder import desk,play,prior
from .optical_drift import OpticalDrift

ROOT = Path('artifacts/cl1106_gap_play')
ROLES = ('startup','nominal')
SOURCE = clock.bridge.ROOT/'results.json'


def path(g):
    return ROOT/f'part-{g}.json.gz'


def deadline(marks,age,prior_accel):
    seen = []
    first = None
    for mark in marks:
        if mark[2] is None:
            continue
        seen.append(mark)
        if first is None and len(seen)>=3 and clock.low(seen):
            first = len(seen)-2
        if first is not None and len(seen)==first+3:
            target = clock.arrival(seen[first:],prior_accel)
            return None if target is None else (target-age)*.001
    return None


@contextmanager
def episode(engine,g,item,last,learner):
    marks = []
    consumed = 0
    original = OpticalDrift.observe
    gravity = json.loads(SOURCE.read_bytes())['prior']
    def observe(self,row):
        marks.append(row)
        return original(self,row)
    def send(header,sample):
        nonlocal consumed
        if header and not header.get('pause'):
            header = dict(header,law='carry')
        if sample is not None and 'samples' in sample:
            consumed += len(sample['samples'])
            assert consumed<=len(marks)
            age = learner.age if learner.mode=='startup' else 50
            current = clock.bridge.simulated(dict(detections=marks[:consumed]))
            stamp = deadline(current,age,gravity)
            if stamp is not None:
                onset = next(m['gate']['read'] for m in marks if m['gate']['verified'])
                sample = dict(sample,deadline=stamp+onset+.5)
        return engine(header,sample)
    with patch.object(OpticalDrift,'observe',observe),prior.episode(send,g,item,last,learner) as out:
        yield out


@contextmanager
def setup():
    with (desk.setup(),patch.multiple(play,ROOT=ROOT,ROLES=ROLES,SCRIPT='gap_play',
                                      Calibration=prev.Memory,episode=episode)):
        yield


if __name__=='__main__':
    with setup():
        play.generate(int(sys.argv[1]))
