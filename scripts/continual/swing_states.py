"""CL1107. Capture the baseline trajectory before every CL1102 stroke."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import offer_capture as capture,inward_play as run

ROOT = Path('artifacts/cl1107_swing_join')
TAPE = run.ROOT/'original/live-0.json.gz'


def points(slot,files):
    files.update((Path(__file__),Path(run.__file__)))
    games = run.train.load(TAPE,files)['games']
    summary = run.train.load(run.ROOT/'results.json',files)['stats']['original']
    assert len(games)==24
    for i,g in enumerate(games):
        if i%4!=slot:
            continue
        p, = g['points']
        assert g['complete'] and p['reason']=='arm_fault'
        assert g['returns']==summary['scores'][i]==p['closing_count']
        save = {r['tick']:(j,r) for j,r in enumerate(g['requests'])}
        assert len(save)==p['offers']==1+g['returns']
        yield i,p,save


def cases(slot,files):
    with patch.multiple(capture,ROOT=ROOT,points=points):
        yield from capture.cases(slot,files)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    with patch.multiple(capture,ROOT=ROOT,points=points):
        capture.capture(int(sys.argv[1]))
