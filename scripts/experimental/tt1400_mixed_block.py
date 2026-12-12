"""Does the low block help against the physical spin partner on the TT1366 roster?"""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1396_marked_block as F, tt1366_spin_games as B
from .tt4_transfer_trial import _hash,_read,_write

H = F.H
ROOT = Path('artifacts/tt1400_mixed_block')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(B.PLAN)
    files = [Path(__file__),Path(B.__file__),Path(F.__file__),B.PLAN,B.ROOT/'prior.json',
             B.ROOT/'summary.json',F.PLAN,F.ROOT/'fixed.json',H.PLAN]
    p['pins'].update(_read(F.PLAN)['pins'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert p['start']==_read(F.PLAN)['start']
    p.update(fixed=_read(F.PLAN)['fixed'],roles=['fixed'],
        method='All 12 TT1366 historical starts with the prior online player, '
        'identical starting memory and reactive spin partner, adding only the '
        'frozen TT1396 block. No opening exception. Eight baseline historical '
        'triggers were known including two successful openings. Compare the '
        'first changed strokes on identical prefixes, losses on openings, '
        'actual later changes and scores. No qualifications or refitting.',
        gate='Require net two improvements on first matched changes, no new '
        'immediate loss, higher total, no lower median and >=99% replies.')
    _write(PLAN,p)


def run(slot):
    with (patch.object(H.H,'S',B.S),patch.object(H,'INDICES',_read(PLAN)['indices']),
          patch.multiple(F,ROOT=ROOT,PLAN=PLAN)):
        F.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
