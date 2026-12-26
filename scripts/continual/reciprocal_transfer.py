"""CL1507. Continuous action transfer from observed reciprocal impulse response."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import optical_action as previous
from .optical_action import bench,wide,COEFFICIENTS

ROOT = Path('artifacts/cl1507_response_transfer')
DECK = ROOT/'deck.json'
ROLES = ('carry','hard','original','alternative')
LEVELS = (25.,)*3+(80.,)*6+(25.,)*3


def coordinate(ratio):
    if not np.isfinite(ratio) or ratio<=0:
        raise ValueError('An impulse needs positive finite response')
    a,b = COEFFICIENTS
    return float(np.clip((1./ratio-1./a)/(1./b-1./a),0.,1.))


class Response(previous.Response):
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError('Unknown comparison')
        super().__init__('carry' if role in ('carry','hard') else role)
        self.continuous = role=='carry'
        self.fraction = 0.

    def observe(self,ratio):
        super().observe(ratio)
        if ratio is not None:
            self.fraction += (coordinate(ratio)-self.fraction)*(2./3.)

    def choose(self):
        return self.fraction if self.continuous else super().choose()


def combine(first,second,fraction):
    if not 0.<=fraction<=1.:
        raise ValueError('Outside learned interval')
    if fraction==0.:
        return first
    if fraction==1.:
        return second
    return (1.-fraction)*first+fraction*second


class Player(previous.Player):
    def __init__(self,role,earlier,bank):
        super().__init__('carry',earlier,bank)
        self.response = Response(role)

    def direct(self,key):
        ids,w = wide.decoder.address(self.acquired[0],key[:6])
        c = combine(w@self.codes[0][ids],w@self.codes[1][ids],self.selected)
        return wide.widened(c,key[2]*60.,self.origin,self.bank.limits)[1]


class Rally(previous.Rally):
    def __init__(self,role,earlier,bank):
        self.player = Player(role,earlier,bank)
        self.collecting = False


def allocate():
    origin = bench.prior.DECK
    source = json.loads(origin.read_text())
    deck = source['deck']
    assert len(deck['assessment'])==24
    deck['assessment'] = deck['assessment'][12:]
    files = [Path(__file__),origin,ROOT/'PROTOCOL.md',Path(previous.__file__)]
    with DECK.open('x') as f:
        json.dump(dict(deck=deck,pins=previous.practice.pins(files)),f,allow_nan=False)
        f.write('\n')


def run(slot):
    deck = json.loads(DECK.read_text())
    assert all(bench.prior.digest(k)==v for k,v in deck['pins'].items())
    assert len(LEVELS)==len(deck['deck']['assessment'])
    with (patch.multiple(previous,ROOT=ROOT,ROLES=ROLES,LEVELS=LEVELS,Rally=Rally),
          patch.object(bench.prior,'DECK',DECK)):
        previous.run(slot)


if __name__=='__main__':
    if sys.argv[1]=='allocate':
        allocate()
    else:
        run(int(sys.argv[1]))
