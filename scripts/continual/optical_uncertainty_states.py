"""CL1565. Recover original CL930 states only in games with short decisions."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import offer_capture as capture, pace_games as run

ROOT = Path('artifacts/cl1565_optical_uncertainty')
TAPE = run.ROOT/'original/live-1.json.gz'


def points(slot,files):
    files.update((Path(__file__),Path(run.__file__)))
    games = run.train.load(TAPE,files)['games']
    summary = run.train.load(run.ROOT/'results.json',files)['stats']['original']
    assert len(games)==24 and slot==0
    for i,g in enumerate(games):
        save = {r['tick']:(j,r) for j,r in enumerate(g['requests']) if r['revision']['length']<=4}
        if not save:
            continue
        p, = g['points']
        assert g['complete'] and p['reason']=='arm_fault'
        assert g['returns']==summary['scores'][i]==p['closing_count']
        yield i,p,save


def cases(files):
    with patch.multiple(capture,ROOT=ROOT,points=points):
        yield from capture.cases(0,files)


if __name__=='__main__':
    sys.setrecursionlimit(6500)
    with patch.multiple(capture,ROOT=ROOT,points=points):
        capture.capture(0)
