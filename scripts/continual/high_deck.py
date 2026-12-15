"""CL134. Allocate a new set of 16 openings and continuation cards."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import windup_deck as previous,live_high as pilot
from .windup_deck import old,_read,_write,digest

ROOT = Path('artifacts/cl134_high_transfer')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2406_cl134_roster'
DECK = RESERVE/'allocation.json'
SOURCE = ROOT/'sources.json.gz'
SEED = 31634000


def validate(deck):
    previous.validate(deck)
    a = _read(previous.DECK)['deck']['fingerprints']
    b = deck['fingerprints']
    assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())
    with np.load(pilot.face.DATA) as f:
        assert set(map(int,b)).isdisjoint(f['launch'])


def design():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not DECK.exists()
    proof = pilot.ROOT/'results.json'
    result = _read(proof)
    assert all(row['passed'] for row in result['contrasts'].values())
    assert all(digest(k)==v for k,v in result['pins'].items())
    with patch.multiple(alloc,ROOT=RESERVE,SEED=SEED,N=16):
        deck,count,sources = alloc.allocate()
    validate(deck)
    _write(SOURCE,sources)
    RESERVE.mkdir(exist_ok=True)
    files = (SOURCE,PLAN,Path(__file__),Path(alloc.__file__),previous.DECK,proof,pilot.face.DATA)
    _write(DECK,dict(deck=deck,seed=SEED,allocator_files=count,study=str(PLAN),
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(count,[r['id'] for r in deck['assessment']])


if __name__=='__main__':
    design()
