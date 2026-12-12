"""Repeat the common wrist camera test with the TT1064 longer paddle neck."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt1056_diagonal_brace as brace, tt1064_clear_grasp as grip
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1057_clear_fixture')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(brace.PLAN)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f)
                      for f in (Path(__file__),Path(grip.__file__),brace.PLAN,brace.ROOT/'summary.json')})
    p['method'] = ('Repeat TT1056 with the TT1064 blade seated 6 mm farther from '
        'the adjacent jaw. Use the new grasp on both tasks. The camera optics, '
        'support and optical calibration are unchanged. Historical development '
        'repeat of the same two TT starts and one drop, same control limits. '
        'No transfer of motor memory between tasks in this hardware check.')
    _write(PLAN,p)


def run(core):
    with grip.longer_neck(), patch.multiple(brace,ROOT=ROOT,PLAN=PLAN):
        brace.run(core)
    assert _read(ROOT/'summary.json')['hardware']['blade_grip_m']>0


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('design','run'))
    parser.add_argument('--core',type=int,default=3)
    args = parser.parse_args()
    design() if args.stage=='design' else run(args.core)
