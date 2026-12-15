"""CL088. Enumerate whole native games under a small set of public policies."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import live_impulse as live,switch_deck as deck
from .switch_deck import ROOT,PLAN,_read,_write,digest

ANGLES = (.11,-.11,.13,-.13)
FIXED = {'zero':0.,'positive':.12,'negative':-.12}
ROLES = (*FIXED,'reset')


def folder(slot,role):
    return ROOT/f'case-{slot}'/role/'direct'


def protocol(slot,role):
    p = live.protocol(slot,role)
    p['pins'][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(Path(__file__))
    p.update(rotations=live.self_view.DEGREES.tolist(),gate='CL088 intermediate attachments only.')
    return p


class Calibration(live.Calibration):
    def __init__(self,arm,shift,role):
        super().__init__(arm,shift,'reset' if role=='reset' else 'zero')
        self.amount = FIXED.get(role,0.)


def context():
    return patch.multiple(live,ROOT=ROOT,PLAN=PLAN,deck=deck,ANGLES=ANGLES,ROLES=ROLES)


def run(slot,role):
    capture = live.self_view.capture
    index = iter(range(4))
    def rotate(mj,views,original):
        return capture(mj,views,live.self_view.rotation(next(index)))
    # Keep CL087 protocol builder available while the runner uses CL088 pins.
    build = live.protocol
    def plan(i,name):
        with patch.object(live,'protocol',build):
            return protocol(i,name)
    with (context(),patch.object(live.self_view,'capture',rotate),
          patch.multiple(live,Calibration=Calibration,protocol=plan)):
        live.run(slot,role)
    assert next(index,None) is None


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
