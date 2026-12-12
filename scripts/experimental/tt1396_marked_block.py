"""Tag the new block as deliberately withholding credit from the displaced policy."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import tt1395_block_games as H
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1396_marked_block')
PLAN = ROOT/'protocol.json'


class Marked(H.Select):
    def step(self,*args):
        u = super().step(*args)
        if self.low is not None:
            self.choice = dict(low_block=True,clock=None,slow=False)
        return u


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert not list(H.ROOT.glob('fixed-*.json.gz'))
    p = _read(H.PLAN)
    for f in (Path(__file__),H.PLAN):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p['repair'] = ('TT1395 prior remains the comparator. TT1395 fixed stopped in the '
                   'first public verification because TT811 reserves an absent record '
                   'for missing +10 vision. Mark low_block explicitly, leaving clock '
                   'empty and all prior skill credit absent. Same outputs, assignment, '
                   'memory rules and gate. Require complete public command verification.')
    _write(PLAN,p)


def run(slot):
    with patch.multiple(H,ROOT=ROOT,PLAN=PLAN,Select=Marked):
        H.run('fixed',slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
