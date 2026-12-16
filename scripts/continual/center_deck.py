"""CL349. Reserve one previously unassigned panel and check for overlap."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import long_attribution as old,center_play as center
from .long_attribution import _read,_write,digest

ROOT = Path('artifacts/cl349_center_panel')
RESERVE = ROOT.parent/'tt2419_cl349_roster'
ALLOCATION = RESERVE/'allocation.json'
SEED = 31849000


def check(deck,files):
    b = deck['fingerprints']
    assert len(set(b.values()))==len(b)==40
    assert len(deck['assessment'])==24 and len(deck['continuation_ids'])==16
    assert {str(r['id']) for r in deck['assessment']}|set(map(str,deck['continuation_ids']))==set(b)
    for path in ROOT.parent.glob('tt24*_cl*_roster/allocation.json'):
        if path==ALLOCATION or int(path.parent.name[2:6])>=2419:
            continue
        files.add(path)
        a = _read(path)['deck']['fingerprints']
        assert set(b).isdisjoint(a) and set(b.values()).isdisjoint(a.values())
    past = set(old.roster.job.practice.load(files)[0]['launch'])
    for k in range(4):
        path = center.ROOT/'online'/f'live-{k}.json.gz'
        files.add(path)
        past.update(p['card']['id'] for g in _read(path)['games'] for p in g['points'])
    assert past.isdisjoint(map(int,b))


def allocate():
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not ALLOCATION.exists()
    evidence = center.ROOT/'results.json'
    assert _read(evidence)['keep']
    with patch.multiple(alloc,ROOT=RESERVE,N=24,SEED=SEED):
        deck,n,sources = alloc.allocate()
    src = ROOT/'sources.json.gz'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(alloc.__file__),
             Path(alloc.C.source.J.F.F.A.roster.__file__),evidence}
    check(deck,files)
    _write(src,sources)
    RESERVE.mkdir(exist_ok=True)
    _write(ALLOCATION,dict(deck=deck,seed=SEED,allocator_files=n,study=str(ROOT/'PROTOCOL.md'),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(n,[c['id'] for c in deck['assessment']])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    allocate()
