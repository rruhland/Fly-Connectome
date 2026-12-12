"""Produce varied deep training approaches with a real far paddle and TT994."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2090_depth_geometry as H
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2102_deep_drill')
F,Q = H.Z.J.F,H.Z.P.partner
PANELS = [1745,1940,1952,2044]
PROFILE = 'tt2102-deep-drill-v1'


def request(card,leg,previous):
    return 'depth' if leg else 'regular'


@contextmanager
def enabled(a):
    with patch.multiple(Q,PROFILE=PROFILE,request=request),Q.enabled(a) as p:
        yield p


def check_game(game):
    with patch.multiple(Q,PROFILE=PROFILE,request=request):
        Q.check_game(game)


def design():
    ROOT.mkdir()
    src = H.Z.P.ROOT/'prior/protocol.json'
    base = _read(src)
    seen = set(base['deck']['fingerprints'])
    releases = set(base['deck']['fingerprints'].values())
    for slot,panel in enumerate(PANELS):
        deck, = ROOT.parent.glob(f'tt{panel}_*/prior/protocol.json')
        roster = _read(deck)['deck']
        ids = roster['fingerprints']
        assert seen.isdisjoint(ids) and releases.isdisjoint(ids.values())
        seen.update(ids)
        releases.update(ids.values())
        d = ROOT/str(slot)/'prior'
        d.mkdir(parents=True)
        paths = [Path(__file__),Path(H.__file__),Path(F.__file__),Path(Q.__file__),src,deck]
        p = dict(base,pins={**base['pins'],**F.W.T.G.B.A.pins(paths)},deck=roster,seed=roster['seed'],
            source=str(deck),panel=panel,
            method='Historical training starts only. TT2081 prior on each earlier '
            '12-start deck independently. Use TT2080 physical depth request on '
            'every earned reply, including after a deep shot. Keep timed reach '
            'tests, stock fallbacks, and native physics. Count actual delivered '
            'depth, and use uncalibrated TT1781 alerts at onset for training. '
            'Held TT2081 deck excluded by launch and release. No qualification.',
            gate='Seek at least 24 optical alerts across 48 practice starts.')
        assert all(_hash(Path(k))==v for k,v in p['pins'].items())
        _write(d/'protocol.json',p)


@contextmanager
def study(slot):
    with patch.object(F,'ROOT',ROOT/str(slot)),patch.object(F.L.G.L.O,'S',sys.modules[__name__]):
        yield


def play(slot):
    with study(slot):
        F.play('prior',slot)


def witness(slot):
    with study(slot):
        F.witness('prior')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
