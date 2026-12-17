"""CL428. Reserve independent games for testing a single image stream."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import live_velocity_deck as previous
from .live_velocity_deck import _read,_write,digest

ROOT = Path('artifacts/cl428_shared_frames')
RESERVE = ROOT.parent/'tt2421_cl428_roster'
ALLOCATION = RESERVE/'allocation.json'
SEED = 31842800


def allocate():
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not ALLOCATION.exists()
    with patch.multiple(alloc,ROOT=RESERVE,N=16,SEED=SEED):
        deck,n,sources = alloc.allocate()
    src = ROOT/'sources.json.gz'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(previous.__file__),Path(alloc.__file__),
             Path(alloc.C.source.J.F.F.A.roster.__file__),previous.ALLOCATION}
    previous.check(deck,files)
    old = _read(previous.ALLOCATION)['deck']['fingerprints']
    assert set(old).isdisjoint(deck['fingerprints'])
    assert set(old.values()).isdisjoint(deck['fingerprints'].values())
    _write(src,sources)
    RESERVE.mkdir(exist_ok=True)
    _write(ALLOCATION,dict(deck=deck,seed=SEED,allocator_files=n,study=str(ROOT/'PROTOCOL.md'),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(n,[c['id'] for c in deck['assessment']])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    allocate()
