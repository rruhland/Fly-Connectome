"""Defend all 12 TT1366 games under the opt-in short-clip partner."""
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == '__main__':
    sys.setrecursionlimit(4000)

from . import tt1366_spin_games as cohort, tt1850_net_fallback as partner
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1852_net_controls')


def run():
    ROOT.mkdir(exist_ok=True)
    receipt = cohort.ROOT/'prior.json'
    files = [Path(__file__),Path(partner.__file__),Path(partner.D.__file__),cohort.PLAN,receipt]
    assert all(_hash(Path(f))==h for f,h in _read(cohort.PLAN)['pins'].items())
    for i,h in enumerate(_read(receipt)['files']):
        f = cohort.ROOT/f'prior-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
    assert len(files)==17
    p = dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
             method='All 12 archived TT1366 games. Issue their recorded direct controls '
             'against TT1850. Require bit-identical event and placement hashes on '
             'every point and check the referee counts. This is native replay only.')
    _write(ROOT/'protocol.json',p)
    base = cohort.G.M
    with (patch.multiple(base.N, ROOT=cohort.ROOT, PLAN=cohort.PLAN, S=partner),
          patch.object(base.W, 'ROOT', ROOT)):
        base.W.run('switch')


if __name__=='__main__':
    run()
