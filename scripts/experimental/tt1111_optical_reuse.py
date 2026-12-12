"""Replicate the effect of longer camera calibration on fresh physical drops."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1110_common_body as J
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1111_optical_reuse')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = J.check()
    r = _read(J.ROOT/'summary.json')
    assert r['fit']==_hash(J.FIT) and sum(a['censored'] and a['role']=='long' for a in r['rows'])==3
    files = [Path(__file__),Path(J.__file__),J.PLAN,J.ROOT/'summary.json',J.FIT]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(seeds=J.P.CONFIRM_SEEDS[13:17],roles=['long','short'],
        method='TT1110 intact. Pair the two already saved camera memories '
        'on eight additional drops under the same two changed physical '
        'settings. Use fresh table tennis only initial estimates on every '
        'drop with no previous bounce updates. Observe through wrist alone. '
        'Every camera model remains frozen after table tennis. Each arm '
        'may update its collision and gravity estimates online. All '
        'physical releases continue to loss or 420 controls. Report each '
        'drop, compute seven-second survivals and paired wins and losses.',
        gate='Require >=6/8 seven-second survivals and >=2 more than '
        'short for clear evidence favoring longer calibration. Otherwise '
        'report uncertain transfer. No selecting a replacement motor.')
    _write(PLAN,p)


def invoke(task,*args):
    p = _read(PLAN)
    with patch.multiple(J,ROOT=ROOT,PLAN=PLAN,ROLES=tuple(p['roles'])):
        task(*args)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    elif sys.argv[1]=='run':
        invoke(J.run,sys.argv[2])
    else:
        invoke(J.report)
