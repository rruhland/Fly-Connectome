"""CL387. Capture matched full-physics starts at every CL384 cue."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import offer_capture as base,live_consensus as live
from .offer_capture import digest, _read, _write

ROOT = Path('artifacts/cl387_earned_replies')
SOURCE = ('robust','frozen')


def points(slot,files):
    role = SOURCE[slot//2]
    path = live.ROOT/role/f'live-{live.ROLES.index(role)}.json.gz'
    files.update([path,Path(__file__),Path(live.__file__)])
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items()) and d['role']==role
    for i,g in enumerate(d['games']):
        if i%2!=slot%2:
            continue
        p, = g['points']
        save = {r['tick']:(j,r) for j,r in enumerate(g['requests'])}
        assert len(save)==p['offers']==g['returns']+1
        yield i,p,save


def cases(slot,files):
    with patch.multiple(base,ROOT=ROOT,points=points):
        yield from base.cases(slot,files)


if __name__=='__main__':
    with patch.multiple(base,ROOT=ROOT,points=points):
        base.capture(int(sys.argv[1]))
