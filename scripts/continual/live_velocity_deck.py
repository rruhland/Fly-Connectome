"""CL407. New development starts disjoint from all recorded practice movements."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import center_deck as base,motion_attention_fit as fit
from .center_deck import _read,_write,digest

ROOT = Path('artifacts/cl407_live_velocity')
RESERVE = ROOT.parent/'tt2420_cl407_roster'
ALLOCATION = RESERVE/'allocation.json'
SEED = 31840700


def check(deck,files):
    b = deck['fingerprints']
    assert len(set(b.values()))==len(b)
    assert len(deck['assessment'])==16
    assert {str(r['id']) for r in deck['assessment']}|set(map(str,deck['continuation_ids']))==set(b)
    for path in ROOT.parent.glob('tt24*_cl*_roster/allocation.json'):
        if int(path.parent.name[2:6])>=2420:
            continue
        files.add(path)
        a = _read(path)['deck']['fingerprints']
        assert set(b).isdisjoint(a) and set(b.values()).isdisjoint(a.values())
    ids,_,_ = fit.load(files)
    assert set(ids[:,0]).isdisjoint(map(int,b))


def allocate():
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not ALLOCATION.exists()
    with patch.multiple(alloc,ROOT=RESERVE,N=16,SEED=SEED):
        deck,n,sources = alloc.allocate()
    src = ROOT/'sources.json.gz'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(alloc.__file__),Path(fit.__file__),
             Path(alloc.C.source.J.F.F.A.roster.__file__)}
    check(deck,files)
    _write(src,sources)
    RESERVE.mkdir(exist_ok=True)
    _write(ALLOCATION,dict(deck=deck,seed=SEED,allocator_files=n,study=str(ROOT/'PROTOCOL.md'),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(n,[c['id'] for c in deck['assessment']])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    allocate()
