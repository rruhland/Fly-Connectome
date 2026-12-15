"""CL163. Reserve unseen starts and isolate the practiced optical response."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import arc_deck as previous,drive_trials_score as trial
from .arc_deck import _read,_write,digest

ROOT = Path('artifacts/cl163_pan_games')
PLAN = ROOT/'PROTOCOL.md'
BANK = ROOT/'optical.npz'


class Deck:
    old = previous.Deck.old
    __file__ = __file__

    def __init__(self,k):
        assert k in (0,1)
        self.k = k
        self.SEED = 31663000+k*1000
        self.root = ROOT/f'panel-{k}'
        self.reserve = ROOT.parent/f'tt{2412+k}_cl163_roster'
        self.DECK = self.reserve/'allocation.json'

    def validate(self,deck):
        previous.Deck(1).validate(deck)
        b = deck['fingerprints']
        for path in [previous.Deck(1).DECK]+([Deck(0).DECK] if self.k else []):
            a = _read(path)['deck']['fingerprints']
            assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())
        with np.load(BANK) as f:
            assert set(map(int,b)).isdisjoint(f['launch'])

    def allocate(self):
        from scripts.experimental import tt1126_wrist_fresh as alloc
        assert not self.DECK.exists()
        path = (Deck(0).root if self.k else trial.pan_drive.ROOT)/'results.json'
        r = _read(path)
        assert r['passed'] if self.k else r['live']
        assert all(digest(k)==v for k,v in r['pins'].items())
        d = trial.prior.source.load()[0][0]
        if not self.k:
            np.savez_compressed(BANK,launch=d['launch'],estimate=d['estimate'],onset=d['onset'],
                                gap=d['observation'][:,[1,3]])
        with patch.multiple(alloc,ROOT=self.reserve,SEED=self.SEED,N=16):
            deck,count,sources = alloc.allocate()
        self.validate(deck)
        self.root.mkdir(exist_ok=True)
        src = self.root/'sources.json.gz'
        _write(src,sources)
        self.reserve.mkdir(exist_ok=True)
        files = (src,PLAN,Path(__file__),Path(alloc.__file__),Path(previous.__file__),path,BANK,
                 trial.prior.ROOT/'results.json')
        _write(self.DECK,dict(deck=deck,seed=self.SEED,allocator_files=count,study=str(PLAN),
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
        print(count,[r['id'] for r in deck['assessment']],flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    Deck(int(sys.argv[1])).allocate()
