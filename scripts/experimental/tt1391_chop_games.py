"""Integrated historical spin practice under the original TT1355 acceptance criteria."""
from pathlib import Path
from unittest.mock import patch
import sys

from . import tt1390_chop_change as S
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1391_chop_games')
PLAN = ROOT/'protocol.json'
control = S.cut.panel


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(control.PLAN)
    files = [Path(m.__file__) for m in (S, S.cut, control)]
    files += [Path(__file__), control.PLAN, control.ROOT/'summary.json', control.ROOT/'switch.json',
              ROOT.parent/'tt1367_spin_audit/summary.json', S.cut.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='Same TT1366 twelve historical openings, initial TT994 prior player and '
        'continuous updates. TT1285 nominal target draw. Seeded slower TT1368 chop search '
        'after favorable spin or pace and for backspin calls. After a selected chop use '
        'an 87% conditional drive request on the next earned reply. Unchanged native '
        'limits, TT1220 guard, player interface and legal referee. Full native reissue. '
        'Evaluate TT1355 five checks plus actual spin after the bounce and joint changes.',
        timing='Fast pace at y=-1.10 is at least 3.90 m/s. Short pickup is a paddle touch '
        'less than .15 s after the bounce. Fast and deep uses the TT1275 bounce, '
        '4 m/s and .75 m. Count consecutive changes only on earned shots in a point. '
        'Report changes in speed, timing and measured spin with both cutoff and '
        'continuous summaries. No test-set or causal interpretation.')
    _write(PLAN, p)


def execute(stage, *args):
    assert all(_hash(Path(f)) == h for f, h in _read(PLAN)['pins'].items())
    with patch.multiple(control.G.M, ROOT=ROOT, PLAN=PLAN, S=S):
        control.G.M.execute(stage, *args)


if __name__ == '__main__':
    if sys.argv[1] == 'design':
        design()
    else:
        execute(*sys.argv[1:])
