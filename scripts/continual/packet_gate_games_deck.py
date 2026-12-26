"""CL1571. Allocate a new eight-start development roster once."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import optical_uncertainty as gate, packet_calibration_archive as source
from .signed_response_archive import digest

ROOT = Path('artifacts/cl1571_packet_gate_games')
RESERVE = ROOT.parent/'tt2432_cl1571_roster'
DECK = RESERVE/'allocation.json'
N = 8
SEED = 31975710
PRACTICE = source.archive.DATA/source.PANELS[486]


def allocate():
    sys.setrecursionlimit(6500)
    from scripts.experimental import tt1126_wrist_fresh as allocator
    from . import fresh_revision as prior
    assert not DECK.exists()
    with patch.multiple(allocator,ROOT=RESERVE,N=N,SEED=SEED):
        deck,n,sources = allocator.allocate()
    src = ROOT/'sources.json.gz'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(allocator.__file__),
             Path(allocator.C.source.J.F.F.A.roster.__file__),Path(gate.__file__),
             Path(gate.cal.__file__),Path(prior.job.__file__),Path(prior.job.revise.__file__),
             PRACTICE,gate.ROOT/'results.json'}
    b = deck['fingerprints']
    assert len(set(b.values()))==len(b)==N+16 and len(deck['assessment'])==N
    assert {str(c['id']) for c in deck['assessment']}|set(map(str,deck['continuation_ids']))==set(b)
    for path in ROOT.parent.glob('tt24*_cl*_roster/allocation.json'):
        old = prior._read(path)['deck']['fingerprints']
        assert set(b).isdisjoint(old) and set(b.values()).isdisjoint(old.values())
        files.add(path)
    assert set(map(int,b)).isdisjoint(prior.base.fit.load(files)[0][:,0])
    prior._write(src,sources)
    RESERVE.mkdir(exist_ok=True)
    prior._write(DECK,dict(deck=deck,seed=SEED,allocator_files=n,study=str(ROOT/'PROTOCOL.md'),
                 pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(n,[c['id'] for c in deck['assessment']])


if __name__=='__main__':
    allocate()
