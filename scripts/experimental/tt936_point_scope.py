"""Keep TT936's registered intervention and open the partner scope per point."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt936_lateral_options as R
from .tt4_transfer_trial import _read,_write,_hash

PLAN = R.ROOT/'point-scope.json'
partner = R.S.C.NEAR.local.partner
enabled = partner.enabled
play = R.point


def design():
    assert not PLAN.exists()
    files = [Path(__file__),R.PLAN,*R.ROOT.glob('pair-*.json.gz')]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        repair='TT524 rejected opponent helper entries from another '
        'launch at the second point. Open an independent partner '
        'context per physical point. Preserve cases, measurements, '
        'original script, criteria and first completed point.'))


def point(m,job):
    with enabled([]):
        return play(m,job)


def run():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with patch.object(partner,'enabled',lambda _:nullcontext()),patch.object(R,'point',point):
        R.run()
    target = R.ROOT/'summary.json'
    _write(target,dict(_read(target),scope=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]]()
