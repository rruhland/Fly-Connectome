"""CL353. Exact CL351 arena states for offline diagnostic training only."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import offer_capture as prior,opening_drop as source
from .offer_capture import digest,_read,_write

ROOT = Path('artifacts/cl353_native_access')


def points(slot,files):
    files.update(Path(x.__file__) for x in (source,source.study))
    for i,(level,p,_,r,cue) in enumerate(source.cases(files)):
        if i%4==slot:
            yield i,p,{cue:(0,r)}


def capture(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w
    call = w.replay
    def replay(a,p,count):
        level = max(p['damping'])
        trace = []
        with source.study.material(a,level,trace):
            result = call(a,p,count)
        assert trace==p['damping']
        return result
    def write(path,d):
        d['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
        _write(path,d)
    with patch.multiple(prior,ROOT=ROOT,points=points,_write=write),patch.object(w,'replay',replay):
        prior.capture(slot)


def cases(slot,files):
    with patch.multiple(prior,ROOT=ROOT,points=points):
        yield from prior.cases(slot,files)


if __name__=='__main__':
    capture(int(sys.argv[1]))
