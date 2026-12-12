"""TT1355 comparison under the same starting policy, deck, targets and guard."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1365_reactive_spin as S
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1366_spin_games')
PLAN = ROOT/'protocol.json'
G = S.prior


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(G.PLAN)
    files = [Path(m.__file__) for m in (S, G, S.audit)]
    files += [Path(__file__), G.PLAN, G.ROOT/'summary.json', G.ROOT/'switch.json',
              ROOT.parent/'tt1356_spin_delivery/summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT1355 historical training comparison. Retain TT1186 opening assignment, '
        'TT994 starting controller, online learning, TT1285 targets and TT1220 clamp guard. '
        'Seeded brush decisions depend on the previous actual far and table spin. Rank natural '
        'paddle impacts by target accuracy, changes in flight and spin at racket and after bounce. '
        'Keep the TT1355 spin gate. Track signed reversals after the bounce as well. '
        'Report all 12 complete games and fallbacks. Only matched prefixes support paired claims.')
    _write(PLAN, p)


def execute(stage, *args):
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())
    with patch.multiple(G.M, ROOT=ROOT, PLAN=PLAN, S=S):
        G.M.execute(stage, *args)


if __name__ == '__main__':
    if sys.argv[1] == 'design':
        design()
    else:
        execute(*sys.argv[1:])
