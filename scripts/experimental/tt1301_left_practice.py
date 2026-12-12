"""Short live TT1300 practice on previously assigned TT957 openings."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import tt1187_switch_games as base, tt1300_left_partner as S
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1301_left_practice')
PLAN = ROOT/'protocol.json'
HISTORY = ROOT.parent/'tt957_mixed_practice/protocol.json'
N = 12


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(base.L.PLAN)
    old = _read(HISTORY)
    for part in ('keys', 'values'):
        assert set(getattr(p['deck']['fingerprints'], part)()).isdisjoint(
            getattr(old['deck']['fingerprints'], part)())
    pins = p['pins']
    files = [Path(m.__file__) for m in (base, S, S.search, S.S, S.search.guard)]
    files.extend([Path(__file__), HISTORY, base.L.PLAN])
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f)) == digest for f, digest in pins.items())
    _write(PLAN, dict(pins=pins, deck=old['deck'], indices=list(range(N)), roles=['prior'],
        start=p['start'], method='First 12 TT957 practice slots in order with original openings. '
        'Independent training fork of the TT994 prior endpoint. All ongoing shots request '
        'a fast deep left drive. Standard partner fallback, TT1220 clamp guard and unchanged '
        'TT994 player. Public observation and command replay through actual arm loss. '
        'Report all earned approaches and score physical supply with TT1275 criteria. '
        'Development only. Exclude this entire practice deck from future tests.'))


def run(core, limit=N):
    with (patch.multiple(base, ROOT=ROOT, PLAN=PLAN, S=S),
          patch.object(base.L, 'N', int(limit))):
        base.run(int(core))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
