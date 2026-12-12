"""Paired practice of TT1437 against TT1455 on TT957 openings."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1455_high_partner as S, tt1437_high_repair as A
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1456_high_practice')
PLAN = ROOT/'protocol.json'
H, K, W = A.G.H, A.G.K, A.G.W
INDICES = list(range(8))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(H.H.PLAN)
    files = [Path(m.__file__) for m in (S, S.search, S.S, S.search.guard, A, A.G, K, H, W)]
    files += [Path(__file__), H.H.PLAN, K.R.rotary.MODEL, K.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    p.update(indices=INDICES, roles=['prior','fixed'], fixed=None,
        method='First eight TT957 historical practice slots in order. Original TT994 endpoint, '
        'independent continual experience for each role. TT1455 far partner requests fast '
        'rising central shots only on earned replies. Normal TT1225 physical fallback. '
        'Unchanged TT1437 public controller versus TT994 prior until arm failure. Count '
        'every earned trigger and compare only common incoming flights and pre-cue commands. '
        'Separate further responses and partner failures. No independent qualification.',
        gate='Require four matched activations for coverage. Seek two net matched saves, '
        'no spoiled returns, higher total and at least 99% replies. Record total exposure '
        'and any opportunity to test losses on prior wins. No new tuning.')
    _write(PLAN,p)


def run(role):
    A.Center.arm = K.R.rotary.Arm()
    with (patch.object(H.H,'S',S),
          patch.multiple(H,ROOT=ROOT,PLAN=PLAN,INDICES=INDICES,Select=A.Center)):
        H.run(role,1)


def replay(role):
    with patch.object(H.H,'S',S), patch.multiple(W,ROOT=ROOT/'replay',
            ROLES={role:sys.modules[__name__]}):
        W.witness(role)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
