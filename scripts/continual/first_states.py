"""CL928. Replay through the first inward optical packet on each follow-up."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import early_motion as vision, stroke_states as states
from .stroke_states import capture

ROOT = Path('artifacts/cl928_first_move')


def points(slot, files):
    files.update((Path(__file__), Path(states.__file__), Path(vision.__file__)))
    games = vision.load(states.PANELS[1], files)['games']
    for i, g in enumerate(games):
        if i%4 != slot:
            continue
        p, = g['points']
        assert g['complete'] and p['reason'] == 'arm_fault'
        obs = p['obs']
        save = {}
        for j, (previous, request) in enumerate(zip(g['requests'], g['requests'][1:]), 1):
            t = request['tick']
            credit = next(k for k in range(previous['tick']+1, t+1) if obs[k][0])
            at, key = vision.read(((obs[k][1], k == t) for k in range(credit, t+1)), 0)
            start = credit+at
            assert key is not None and start < t and start not in save
            assert not np.any(np.asarray(p['actions'][start:t])[:, :5])
            save[start] = j, request
        assert len(save) == g['returns']
        yield i, p, save


def cases(slot, files):
    with patch.multiple(capture, ROOT=ROOT, points=points):
        yield from capture.cases(slot, files)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(capture, ROOT=ROOT, points=points):
        capture.capture(int(sys.argv[1]))
