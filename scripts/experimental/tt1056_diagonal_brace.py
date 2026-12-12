"""Keep the common 134° lens. Route its opaque supports clear of both flight paths."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt1055_two_tasks as both
from .tt4_transfer_trial import _read, _write, _hash

board = both.board
ROOT = Path('artifacts/tt1056_diagonal_brace')
PLAN = ROOT/'protocol.json'
DRAW = board.drawing


def drawing(document, spec, fovy):
    """The TT1055 left strut occludes the descending ball near the lower left.

    Seat supports on opposite rear corners and flank the optical diagonal.
    The original attachment feet, opaque cross-sections, density and inferred
    inertias remain active. Every physical part is rendered.
    """
    DRAW(document, spec, fovy)
    p = np.asarray(spec['aperture'])
    R = np.asarray(spec['axes'])
    for index, side in enumerate((-1, 1)):
        back = p + R @ (side*.011, -side*.010, .016)
        elbow = p + R @ (side*.022, -side*.023, .024)
        for j, (a, b) in enumerate(((board.FOOT[index], elbow), (elbow, back))):
            geom = document.find(f".//geom[@name='tt93_rear_strut_{index}_{j}']")
            geom.set('fromto', board.V(np.r_[a,b]))
    return document


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    p = _read(both.PLAN)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f)
                      for f in (Path(__file__),both.PLAN,both.ROOT/'summary.json')})
    p['method'] = ('After seeing TT1055 wrist-frame occlusion at tick 12, move '
        'only the support joints, retain the identical lens and physical board '
        'placement, and repeat all TT1055 tests. Same existing task-specific motors, '
        'no hidden angle or player retuning. Development repetitions only.')
    _write(PLAN,p)


def run(core):
    with patch.object(board,'drawing',drawing), patch.multiple(both,ROOT=ROOT,PLAN=PLAN):
        both.run(core)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('design','run'))
    parser.add_argument('--core',type=int,default=3)
    args = parser.parse_args()
    design() if args.stage=='design' else run(args.core)
