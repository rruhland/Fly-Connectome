"""CL410. Hold out the shot histories earned by the CL407 reset controller."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import offer_capture as base,live_velocity as source
from .offer_capture import digest,_read,_write

ROOT = Path('artifacts/cl410_random_credit')


def points(slot,files):
    path = source.ROOT/'reset/live-1.json.gz'
    files.update((path,Path(__file__),Path(source.__file__)))
    d = _read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    for i,g in enumerate(d['games']):
        if i%4!=slot:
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
