"""CL075. Reserve new measured releases in the legacy allocator's search path."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import live_wing,live_stand,roll_scale as base
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl075_live_roll')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2400_cl075_roster'
DECK = RESERVE/'allocation.json'
SOURCE = ROOT/'sources.json.gz'
SEED = 31575000
N = 4


def split(deck,slot):
    assert slot in range(4)
    part = slice(slot*N,(slot+1)*N)
    cards = deck['assessment'][part]
    ids = [c['id'] for c in cards]
    extra = deck['continuation_ids'][part]
    assert len(ids)==len(extra)==N
    return dict(assessment=cards,shots={str(k):deck['shots'][str(k)] for k in ids},
                continuation_ids=extra,seed=deck['seed']+slot,
                fingerprints={str(k):deck['fingerprints'][str(k)] for k in ids+extra})


def validate(deck):
    ids = set(map(int,deck['fingerprints']))
    assert len(ids)==len(set(deck['fingerprints'].values()))==32
    assert ids.isdisjoint(r['launch'] for r in _read(base.BASE.ROOT/'cases.json')['rows'])
    for src in (live_wing.SOURCE,live_stand.SOURCE):
        old = _read(src)['deck']['fingerprints']
        assert ids.isdisjoint(map(int,old))
        assert set(old.values()).isdisjoint(deck['fingerprints'].values())
    assert set.union(*(set(split(deck,k)['fingerprints']) for k in range(4)))==set(deck['fingerprints'])


def design():
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1126_wrist_fresh as alloc
    assert not DECK.exists()
    with patch.multiple(alloc,ROOT=RESERVE,SEED=SEED,N=16):
        deck,count,sources = alloc.allocate()
    validate(deck)
    _write(SOURCE,sources)
    RESERVE.mkdir(exist_ok=True)
    files = (SOURCE,PLAN,Path(__file__),Path(alloc.__file__))
    _write(DECK,dict(deck=deck,seed=SEED,allocator_files=count,study=str(PLAN),
       pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(count,[r['id'] for r in deck['assessment']])


if __name__=='__main__':
    design()
