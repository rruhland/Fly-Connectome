"""CL101. Fresh table pilots with new grip and simultaneous camera changes."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from . import grip_switch as earlier,recall_deck as deck,handle
from .recall_deck import ROOT,PLAN,_read,_write,digest

live = earlier.live
ANGLES = (.09,-.09,.15,-.15)
ROLES = ('reset','positive','negative')
DEGREES = np.array([[4,-5,-6],[-3,7,4],[6,1,5],[-5,-4,-7]])
OFFSET_MM = np.array([[4,0,5],[-4,0,-5],[0,4,-5],[0,-4,5]])


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def context():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,ANGLES=ANGLES,ROLES=ROLES)


def protocol(slot,role):
    with context():
        p = live.protocol(slot,role)
    files = [Path(x.__file__) for x in (earlier,handle,handle.prior,handle.prior.vision)]
    files.extend([Path(__file__),handle.ROOT/'results.json'])
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    p.update(rotations=DEGREES.tolist(),offsets=OFFSET_MM.tolist(),gate='CL101 prospective grip pilot only.')
    return p


def run(slot,role):
    capture = live.self_view.capture
    index = iter(range(4))
    def rotate(mj,views,original):
        j = (slot+next(index))%4
        right,up,back = views.axes.T
        x,y,z = OFFSET_MM[j]/1000.
        views.aperture = views.aperture+x*right+y*up-z*back
        return capture(mj,views,Rotation.from_rotvec(np.deg2rad(DEGREES[j])).as_matrix())
    build = live.protocol
    def plan(i,name):
        with patch.object(live,'protocol',build):
            return protocol(i,name)
    with (context(),patch.object(live.self_view,'capture',rotate),
          patch.multiple(live,Calibration=earlier.Calibration,protocol=plan)):
        live.run(slot,role)
    assert next(index,None) is None


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
