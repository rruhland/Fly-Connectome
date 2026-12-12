"""Replicate face aiming on eight new drops in each view. Reset between drops."""
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1114_usable_face as F
from .tt4_transfer_trial import _read,_write,_hash

J,P = F.J,F.P
ROOT = Path('artifacts/tt1125_face_transfer')
PLAN = ROOT/'protocol.json'
VIEWS = ('wrist','hybrid')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(F.PLAN)
    files = [Path(__file__),Path(F.__file__),F.PLAN]
    for v in VIEWS:
        f = F.ROOT/v/'summary.json'
        assert sum(r['censored'] for r in _read(f)['rows'])==2
        files.append(f)
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(profiles=J.P.CONFIRM,seeds=J.P.CONFIRM_SEEDS[17:21],views=VIEWS,
        method='Unchanged shared 134 degree camera, eight practice prefixes, '
        'corrected paddle and TT1114 action. No bounce weights at release. '
        'Each of four new releases faces two previously tested settings '
        'under both camera modes at 60 Hz. Primary outcome survival to '
        'seven seconds. Require native command replay and flight count. '
        'For the paired arm reuse TT1113 stop after two initial sub-five losses.',
        gate='Report per view. At least 6/8 through seven seconds, at least '
        'two in each profile, to advance a camera to matched historical '
        'controls. Compare against the unshifted and the fixed prior on '
        'the identical releases before attributing a gain.')
    _write(PLAN,p)


def run(view,profile):
    assert view in VIEWS
    root = ROOT/view
    root.mkdir(exist_ok=True)
    with (patch.multiple(J,ROOT=root,PLAN=PLAN,ROLES=('long',)),
          patch.multiple(P,ROOT=root,PLAN=PLAN),patch.object(J.D,'Damped',F.Face)):
        if view=='wrist':
            J.run(profile)
        else:
            P.run(profile,1)


def report():
    for view in VIEWS:
        root = ROOT/view
        with patch.multiple(P,ROOT=root,PLAN=PLAN):
            P.report()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
