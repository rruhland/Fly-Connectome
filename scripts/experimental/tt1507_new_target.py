"""Independent prospective test of the TT1506 joint target on 12 new starts."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import contextmanager
from shutil import copyfile
import sys
from . import tt1506_servo_limits as U
from .tt4_transfer_trial import _hash,_read,_write

G,W,L = U.G,U.G.W,U.G.L
ROOT = Path('artifacts/tt1507_new_target')
FOLDER = ROOT/'target'
PLAN = FOLDER/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    FOLDER.mkdir()
    src = U.ROOT/'target'
    p = _read(src/'protocol.json')
    s = _read(src/'fixed.json')
    assert s['stats']['total']>_read(L.ROOT/'prior.json')['stats']['total']
    with patch.multiple(L.F.A,ROOT=ROOT,SEED=15071212,N=12):
        deck,n,sources = L.F.A.allocate()
    for part in ['keys','values']:
        assert not set(getattr(p['deck']['fingerprints'],part)()).intersection(
            getattr(deck['fingerprints'],part)())
    assert not set(map(int,deck['fingerprints'])) & {r['launch'] for r in _read(L.T.R.B.PLAN)['cases']}
    _write(ROOT/'sources.json.gz',sources)
    copyfile(src/'policy.npz',FOLDER/'policy.npz')
    files = [Path(__file__),src/'protocol.json',src/'fixed.json',ROOT/'sources.json.gz',
             FOLDER/'policy.npz',Path(U.__file__),Path(G.__file__),Path(W.__file__)]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.update(deck=deck,allocator_files=n,roles=['prior','fixed'],indices=list(range(12)),
        method='Twelve preassigned fresh TT1366 games per role. Same initial memory, '
        'independent TT994 updates through arm failures. Deploy the unchanged TT1506 '
        'target-only readout after a paid return in this point. Preserve openings, '
        'original scoring and physical opponent. Chosen for its TT1506 historical '
        'advantage. No change to the controller, readout or opponent after enrollment. '
        'Report native witness and actual received switch performance. Development '
        'only. No new qualification claim.')
    _write(PLAN,p)
    print(_hash(PLAN),n,flush=True)


@contextmanager
def study():
    roles = {k:SimpleNamespace(ROOT=FOLDER,PLAN=PLAN) for k in ('prior','fixed')}
    with (patch.multiple(G,ROOT=ROOT),patch.object(G.S,'program',U.array_limits),
          patch.multiple(W,ROOT=FOLDER/'replay',ROLES=roles),
          patch.multiple(L,ROOT=FOLDER,PLAN=PLAN,BANK=FOLDER/'policy.npz')):
        yield


def run(role,slot):
    with study():
        if role=='prior':
            L.run('prior',slot)
        else:
            assert role=='fixed'
            G.run('target',slot)


def witness(role):
    with study():
        W.witness(role)


def report():
    with study():
        G.report('target')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
