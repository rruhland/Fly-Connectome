"""Compare a second physical paddle option for vertical variation on non-deep draws."""
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2101_vertical_audit as A
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2110_rebound_options')
V = A.V
Q,F = V.Q,V.F
PROFILE = 'tt2110-rebound-options-v1'
SEED = 21101212


def choose(p,target,position,velocity,now,short_ball):
    first,info = Q.choose(p,target,position,velocity,now,short_ball)
    req = p.requests[-1]
    k = req['leg']
    kind = Q.request(p.arena.card,k,p.arena.crossings.get(k))
    if kind=='depth' or not first or 'predicted_departure' not in info:
        return first,info
    prior = V.previous(p.arena.events,req['time_s'])
    rng = np.random.default_rng([int(p.arena.card['reply_seed']),k,SEED])
    goal = rng.uniform(3.66,4.) if kind=='arc' else V.aim(p.arena.card,k,prior)
    def measure(stroke,note):
        path = p.flight.path(p.arena.ball,p.arena.velocity,p.arena.spin,-1,
                             bounced=p.arena._received_bounce,horizon=1.16)
        i = np.searchsorted(path[:,0],stroke.eta-.035)
        if i>=len(path):
            return
        raw = p.impact.verify_approach(path[i],stroke)
        if raw is None or not np.allclose(raw[1],note['predicted_departure'],atol=1.e-7,rtol=0):
            return
        post = p.flight.path(*raw,1,bounced=False,horizon=1.05)
        if not len(post):
            return
        u = float(post[0,6])
        note.update(previous_rise=prior,rise_goal=goal,estimated_rise=u)
        return u
    v = measure(first,info)
    if v is None or abs(goal-v)<.25:
        return first,info
    # Vary the pace and arc presented to the physical search. Never change
    # incoming velocity, attachment geometry, or the actual motion limits.
    alt = np.array(target,dtype=float)
    high = goal>2.6
    alt[2] = rng.uniform(1.31,1.42) if high else rng.uniform(.85,.95)
    alt[3] = rng.uniform(2.08,2.60) if high else rng.uniform(4.5,5.15)
    alt[1] = -rng.uniform(1.32,1.51)
    alt[0] *= .8
    other,b = Q.choose(p,alt,position,velocity,now,short_ball)
    w = None
    if other and 'predicted_departure' in b:
        w = measure(other,b)
    switch = w is not None and abs(goal-w)+.04<abs(goal-v)
    note = b if switch else info
    note.update(option=dict(original=v,alternative=w,selected=switch,alternate_target=alt.tolist()))
    return (other if switch else first),note


@contextmanager
def enabled(a):
    with V.enabled(a) as p,patch.multiple(Q.S,choose=choose,PROFILE=PROFILE):
        yield p


def check_game(g):
    with patch.object(Q,'PROFILE',PROFILE):
        Q.check_game(g)
    for p in g['points']:
        for r in p['placements']['requested'][1:]:
            v = r.get('preview') or {}
            if 'estimated_rise' in v:
                prev = V.previous(p['events'],r['time_s'])
                assert prev==v['previous_rise']
                if r.get('family')=='arc':
                    goal = np.random.default_rng([int(p['card']['reply_seed']),r['leg'],SEED]).uniform(3.66,4.)
                else:
                    goal = V.aim(p['card'],r['leg'],prev)
                assert v['rise_goal']==goal


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',sys.modules[__name__]):
        yield


def design():
    d = ROOT/'online'
    d.mkdir(parents=True)
    src = V.ROOT/'online/protocol.json'
    p = _read(src)
    p['pins'].update(F.W.T.G.B.A.pins([Path(__file__),src,A.ROOT/'summary.json']))
    _write(d/'protocol.json',dict(p,source=str(src),
        method='Same historical TT2100 games and gate. Let non-deep arcs and '
        'unbrushed strokes also compete on vertical speed. Generate a second '
        'physical stroke using a deliberately slower and higher or faster and '
        'lower search target, keeping the drawn lateral direction. Compare '
        'forecast to actual separation. Record both options when available.'))


def play(slot):
    with study():
        F.play('online',slot)


def witness():
    with study():
        F.witness('online')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
