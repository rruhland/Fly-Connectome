"""CL152. Reserve fresh launches only after the preceding comparison passes."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import wide_games as earlier, arc_family as arc
from .wide_games import _read,_write,digest

ROOT = Path('artifacts/cl152_arc_games')
PLAN = ROOT/'PROTOCOL.md'


class Deck:
    old = earlier.Deck.old
    __file__ = __file__

    def __init__(self,k):
        assert k in (0,1)
        self.k = k
        self.SEED = 31652000+k*1000
        self.root = ROOT/f'panel-{k}'
        self.reserve = ROOT.parent/f'tt{2410+k}_cl152_roster'
        self.DECK = self.reserve/'allocation.json'

    def validate(self,deck):
        earlier.Deck(1).validate(deck)
        b = deck['fingerprints']
        for path in [earlier.Deck(1).DECK]+([Deck(0).DECK] if self.k else []):
            a = _read(path)['deck']['fingerprints']
            assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())

    def allocate(self):
        from scripts.experimental import tt1126_wrist_fresh as alloc
        assert not self.DECK.exists()
        path = Deck(0).root/'results.json' if self.k else arc.ROOT/'results.json'
        z = _read(path)
        assert z['continue'] if self.k else z['passed']==['refresh']
        assert all(digest(k)==v for k,v in z['pins'].items())
        with patch.multiple(alloc,ROOT=self.reserve,SEED=self.SEED,N=16):
            deck,count,sources = alloc.allocate()
        self.validate(deck)
        self.root.mkdir(exist_ok=True)
        src = self.root/'sources.json.gz'
        _write(src,sources)
        self.reserve.mkdir(exist_ok=True)
        files = (src,PLAN,Path(__file__),Path(alloc.__file__),Path(earlier.__file__),path,Path(arc.__file__))
        _write(self.DECK,dict(deck=deck,seed=self.SEED,allocator_files=count,study=str(PLAN),
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
        print(count,[r['id'] for r in deck['assessment']],flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    Deck(int(sys.argv[1])).allocate()
