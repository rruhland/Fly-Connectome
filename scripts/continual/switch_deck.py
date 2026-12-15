"""CL088. Fresh starts and continuation cards excluded by future allocators."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import impulse_deck as previous
from .impulse_deck import old
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl088_grip_switch')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2402_cl088_roster'
DECK = RESERVE/'allocation.json'
SOURCE = ROOT/'sources.json.gz'
SEED = 31588000


def validate(deck):
    previous.validate(deck)
    a = _read(previous.DECK)['deck']['fingerprints']
    b = deck['fingerprints']
    assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())


def design():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not DECK.exists()
    with patch.multiple(alloc,ROOT=RESERVE,SEED=SEED,N=16):
        deck,count,sources = alloc.allocate()
    validate(deck)
    _write(SOURCE,sources)
    RESERVE.mkdir(exist_ok=True)
    files = (SOURCE,PLAN,Path(__file__),Path(alloc.__file__),previous.DECK)
    _write(DECK,dict(deck=deck,seed=SEED,allocator_files=count,study=str(PLAN),
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(count,[r['id'] for r in deck['assessment']])


if __name__=='__main__':
    design()
