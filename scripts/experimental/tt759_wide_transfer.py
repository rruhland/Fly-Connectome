"""Transfer the unmodified TT758 trigger and physical response to TT756."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt758_wide_response as W, tt756_motor_replication as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt759_wide_transfer')
PLAN = ROOT/'protocol.json'


def design():
    assert _read(W.ROOT/'summary.json')['stats']['both']['advance']
    with patch.multiple(W,ROOT=ROOT,PLAN=PLAN),patch.object(W.P,'ROOT',B.ROOT):
        W.design()
    p = _read(PLAN)
    files = [Path(__file__),W.PLAN,W.ROOT/'summary.json',B.PLAN]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p['method'] = ('Repeat fixed TT758, on TT756 only. Outcomes of original and some forecasts '
        'already inspected during development. No qualification. Same native reissues and controls.')
    p['gate'] = ('Require higher total, no lost wins and better than reverse for support. '
        'Count faults outside the trigger separately. A sparse panel cannot confirm performance.')
    _write(PLAN,p)


if __name__=='__main__':
    cmd = sys.argv[1]
    if cmd=='design':
        design()
    else:
        with patch.multiple(W,ROOT=ROOT,PLAN=PLAN):
            W.report() if cmd=='report' else W.run(int(cmd))
