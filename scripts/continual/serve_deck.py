"""CL255. Allocate previously unassigned starts only after optical verification."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import pan_deck as prior,serve_stream_score as proof
from .pan_deck import digest,_read,_write

ROOT = Path('artifacts/cl255_serve_games')
PLAN = ROOT/'PROTOCOL.md'


class Deck:
    old = prior.Deck.old
    __file__ = __file__
    SEED = 31755000
    reserve = ROOT.parent/'tt2418_cl255_roster'
    DECK = reserve/'allocation.json'
    root = ROOT/'panel-0'

    def __init__(self,k):
        assert k==0
        self.k = k

    def validate(self,deck):
        prior.Deck(1).validate(deck)
        b = deck['fingerprints']
        for p in ROOT.parent.glob('tt24*_cl*_roster/allocation.json'):
            if p==self.DECK:
                continue
            a = _read(p)['deck']['fingerprints']
            assert set(a).isdisjoint(b) and set(a.values()).isdisjoint(b.values())
        practice,test,_ = proof.prior.load(set())
        ids = {r[0] for r in practice+test}
        ids.update(r['launch'] for r in _read(proof.repeat.ROOT/'results.json')['records']['stock'])
        assert ids.isdisjoint(map(int,b))

    def allocate(self):
        from scripts.experimental import tt1126_wrist_fresh as allocation
        assert not self.DECK.exists()
        evidence = proof.ROOT/'results.json'
        verified = proof.report()
        assert verified==_read(evidence)
        assert (verified['starts'],verified['changed'],verified['legal'])==(64,10,60)
        with patch.multiple(allocation,ROOT=self.reserve,SEED=self.SEED,N=16):
            deck,count,sources = allocation.allocate()
        self.validate(deck)
        self.root.mkdir(exist_ok=True)
        src = self.root/'sources.json.gz'
        _write(src,sources)
        self.reserve.mkdir(exist_ok=True)
        files = (src,PLAN,Path(__file__),Path(allocation.__file__),Path(prior.__file__),evidence,proof.BANK)
        _write(self.DECK,dict(deck=deck,seed=self.SEED,allocator_files=count,study=str(PLAN),
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
        print(count,[r['id'] for r in deck['assessment']],flush=True)


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    Deck(0).allocate()
