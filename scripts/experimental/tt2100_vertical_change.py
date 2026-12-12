"""Test vertical variation through physical strokes with observed previous rebound."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2082_depth_audit as J
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2100_vertical_change')
Q,F = J.P.partner,J.F
spin = Q.spin
BASE = spin.evaluate
PROFILE = 'tt2100-vertical-v1'
SEED = 21001212


def previous(events,stamp):
    far = next(e for e in reversed(events) if e['time']<=stamp and
               e.get('collider')=='rival_racket' and e['kind']=='separation')
    return next(e['velocity'][2] for e in events if far['time']<e['time']<=stamp and
                e.get('collider')=='table' and e['kind']=='separation')


def aim(card,leg,prior):
    rng = np.random.default_rng([int(card['reply_seed']),leg,SEED])
    high = rng.random()<.5+.44*np.tanh((2.63-prior)*5)
    return rng.uniform(3.57,4.05) if high else rng.uniform(1.12,1.64)


def evaluate(p,target,req,departure,flight,depth):
    result = BASE(p,target,req,departure,flight,depth)
    if result is None:
        return None
    loss,note = result
    prior = previous(p.arena.events,req['time_s'])
    goal = aim(p.arena.card,req['leg'],prior)
    after = p.flight.path(*departure,1,bounced=False,horizon=.98)
    rise = float(after[0,6])
    note.update(previous_rise=prior,rise_goal=goal,estimated_rise=rise)
    return loss+34*abs(rise-goal),note


@contextmanager
def enabled(a):
    with Q.enabled(a) as p,patch.object(spin,'evaluate',evaluate),patch.object(Q.S,'PROFILE',PROFILE):
        yield p


def check_game(g):
    with patch.object(Q,'PROFILE',PROFILE):
        Q.check_game(g)
    for p in g['points']:
        for r in p['placements']['requested'][1:]:
            v = r.get('preview') or {}
            if 'estimated_rise' in v:
                prev = previous(p['events'],r['time_s'])
                assert prev==v['previous_rise'] and aim(p['card'],r['leg'],prev)==v['rise_goal']


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',sys.modules[__name__]):
        yield


def design():
    d = ROOT/'online'
    d.mkdir(parents=True)
    src = J.P.ROOT/'online/protocol.json'
    p = _read(src)
    p['pins'].update(F.W.T.G.B.A.pins([Path(__file__),Path(J.__file__),src,J.ROOT/'summary.json']))
    _write(d/'protocol.json',dict(p,source=str(src),
        method='TT2081 online reissue. Same deep and arc requests. Only for '
        'regular brushed returns, prefer a sampled rebound velocity conditioned '
        'on the preceding observed table separation. Use first post-bounce '
        'flight sample to rank physical candidates. Check actual variation '
        'from recorded separation, rate, fallback, placement and timing.',
        gate='Require at least two rise changes of 1 m/s, at least three deep '
        'receipts, one high contact at 1.25 m, at least half multi-change, '
        'at least 99 percent answered. These are historical paths.'))


def play(slot):
    with study():
        F.play('online',slot)


def witness():
    with study():
        F.witness('online')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
