"""Carry TT994 through TT1285 challenges with signed spin requests in live play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1286_court_games as M, tt1340_brush_partner as B
from .tt4_transfer_trial import _hash,_read,_write

C = M.S
ROOT = Path('artifacts/tt1355_mixed_spin')
PLAN = ROOT/'protocol.json'
PROFILE = 'tt1355-mixed-spin-v1'
SEED = 13551212


def brush(card,leg):
    return bool(leg and np.random.default_rng([int(card['reply_seed']),leg,SEED]).random()<.5)


def choose(p,target,position,velocity,now,short_ball):
    use = brush(p.arena.card,p.requests[-1]['leg'])
    fn = B.choose if use else C.choose
    return fn(p,target,position,velocity,now,short_ball)


@contextmanager
def enabled(a):
    with (patch.multiple(C.S,PROFILE=PROFILE,draw=C.draw,choose=choose),
          C.S.enabled(a) as partner,B.search.guard.enabled(a)):
        yield partner


def check_game(game):
    with patch.multiple(C.S,PROFILE=PROFILE,draw=C.draw):
        C.S.check_game(game)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(M.PLAN)
    files = [Path(__file__),Path(B.__file__),Path(M.__file__),M.PLAN,M.ROOT/'summary.json',
             ROOT.parent/'tt1315_spin_audit/summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(method='TT1286 matched historical games and carried prior controller. '
        'Keep all target draws, attempt TT1340 signed brushing on a seeded '
        'half of earned requests, otherwise use the unchanged TT1285 search. '
        'Natural contact only. Record fallback, realized spin at racket and '
        'table, actual consecutive transitions, arm responses and timing. '
        'No alteration to camera, motor, referee or native body. Compare '
        'first deliveries, continuous downstream play is unmatched.',
        spin_gate='Seek 99 percent replies and 60 percent multiple changes, '
        'at least four earned racket separations with absolute sidespin '
        'at least 20 rad/s, one consecutive reversal with magnitudes at '
        'least 10 rad/s and one backspin remaining below -20 after bounce. '
        'Report confirmed opportunities separately from human comparisons.')
    _write(PLAN,p)


def execute(stage,*args):
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    with patch.multiple(M,ROOT=ROOT,PLAN=PLAN,S=sys.modules[__name__]):
        M.execute(stage,*args)


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    else:
        execute(*sys.argv[1:])
