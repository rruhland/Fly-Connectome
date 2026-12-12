"""Early partner pilot on TT1186's preassigned practice roster."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1187_switch_games as N, tt1188_switch_witness as W,tt1182_early_partner as S
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1189_early_games')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(N.PLAN)
    files = [Path(__file__),Path(S.__file__),Path(W.__file__),N.PLAN,N.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p['method'] += (' TT1189 replaces TT1180 with TT1182. Prefer an earlier '
        'far stroke and a deeper fast reply. Identical starting state, '
        'same roster and gates. Measure timing over all consecutive '
        'four-contact windows. Seek shorter time between far contacts '
        'and shorter available time after a bounce than TT1187 while '
        'retaining pace and placement changes, both crossings and replies.')
    _write(PLAN,p)


def execute(stage,*args):
    with patch.multiple(N,ROOT=ROOT,PLAN=PLAN,S=S):
        if stage=='witness':
            with patch.object(W,'ROOT',ROOT):
                W.run('switch')
        else:
            getattr(N,stage)(*args)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        execute(*sys.argv[1:])
