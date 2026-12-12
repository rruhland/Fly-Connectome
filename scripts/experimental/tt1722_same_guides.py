"""Control for using new proposal guides independently of depth priority."""

from pathlib import Path
from unittest.mock import patch

from . import tt1720_fast_left as pressure, tt1721_depth_priority as depth
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1722_same_guides')


def run():
    source = depth.ROOT / 'summary.json'
    pairs = depth.ROOT / 'paired.json.gz'
    if _hash(pairs) != _read(source)['pairs']:
        raise ValueError('Changed depth-priority comparison')
    cases = tuple((r['case']['launch'], r['case']['leg']) for r in _read(pairs) if r['actual_gate'])
    with patch.multiple(pressure, ROOT=ROOT, CASES=cases, OFFSETS=depth.OFFSETS):
        pressure.run()
    files = (Path(__file__), Path(depth.__file__), source, pairs, ROOT / 'summary.json', ROOT / 'protocol.json')
    _write(ROOT / 'same-guides-protocol.json', dict(
        pins={str(p.resolve().relative_to(Path.cwd())): _hash(p) for p in files},
        method='Run the identical TT1721 proposal offsets on its successful prefixes '
        'with the ordinary approximate ranking. The coarse depth filter is the sole '
        'difference in the added search. This comparison is conditional on TT1721 success.'))


if __name__ == '__main__':
    run()
