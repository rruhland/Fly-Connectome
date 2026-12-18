"""CL488. One new roster to replicate early sensor feedback without tuning."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import live_revision as job
from .live_revision import prior, game, base, replay, digest
from .reply_value import _read, _write

ROOT = Path('artifacts/cl488_fresh_revision')
RESERVE = ROOT.parent/'tt2422_cl488_roster'
ALLOCATION = RESERVE/'allocation.json'
SEED = 31848800
ROLES = ('online','unit','original')


def allocate():
    from scripts.experimental import tt1126_wrist_fresh as allocator
    assert not ALLOCATION.exists()
    with patch.multiple(allocator,ROOT=RESERVE,N=24,SEED=SEED):
        deck,n,sources = allocator.allocate()
    src = ROOT/'sources.json.gz'
    files = {src,ROOT/'PROTOCOL.md',Path(__file__),Path(allocator.__file__),
             Path(allocator.C.source.J.F.F.A.roster.__file__),Path(job.__file__),
             Path(job.revise.__file__),Path(prior.__file__),Path(base.fit.__file__)}
    b = deck['fingerprints']
    assert len(set(b.values()))==len(b)==40 and len(deck['assessment'])==24
    assert {str(c['id']) for c in deck['assessment']}|set(map(str,deck['continuation_ids']))==set(b)
    for path in ROOT.parent.glob('tt24*_cl*_roster/allocation.json'):
        old = _read(path)['deck']['fingerprints']
        assert set(b).isdisjoint(old) and set(b.values()).isdisjoint(old.values())
        files.add(path)
    assert set(map(int,b)).isdisjoint(base.fit.load(files)[0][:,0])
    _write(src,sources)
    RESERVE.mkdir(exist_ok=True)
    _write(ALLOCATION,dict(deck=deck,seed=SEED,allocator_files=n,study=str(ROOT/'PROTOCOL.md'),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(n,[c['id'] for c in deck['assessment']])


def build(role, train):
    return prior.Rally('frozen',train) if role=='original' else job.Rally(role,train)


@contextmanager
def context():
    write = base._write
    def save(path, data):
        f = Path(__file__)
        data['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        write(path,data)
    with patch.object(prior,'ALLOCATION',ALLOCATION),patch.multiple(
            job,ROOT=ROOT,ROLES=ROLES),patch.object(base,'_write',save),job.context(),patch.object(
            base,'Rally',build):
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    if sys.argv[1]=='allocate':
        allocate()
    else:
        slot = int(sys.argv[1])
        with context():
            (game.run if slot<4 else replay.run)(slot%4)
