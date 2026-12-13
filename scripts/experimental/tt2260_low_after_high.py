"""Allow a shorter table bounce for high-to-low rapid replies."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2170_supported_rise as H
from .tt4_transfer_trial import _read,_write

R,F,S,P = H.R,H.F,H.S,H.P
Q,V = R.Q,R.V
ROOT = Path('artifacts/tt2260_low_after_high')
PROFILE = 'tt2260-low-after-high-v1'
ORIGINAL = Q.choose
SEED = 22201212


def choose(p,target,position,velocity,now,short_ball):
    a = p.arena
    req = p.requests[-1]
    k = req['leg']
    if Q.request(a.card,k,a.crossings.get(k))!='depth':
        return ORIGINAL(p,target,position,velocity,now,short_ball)
    prior = V.previous(a.events,req['time_s'])
    if prior<2.92:
        return ORIGINAL(p,target,position,velocity,now,short_ball)
    rng = np.random.default_rng([int(a.card['reply_seed']),k,SEED])
    goal = prior-rng.uniform(1.06,1.24)
    depth = rng.uniform(.56,.88)
    path = p.flight.path(a.ball,a.velocity,a.spin,-1,bounced=a._received_bounce,horizon=1.16)
    opts = path[(path[:,0]>=.12)&(path[:,2]>(.23 if short_ball else .51))&
                (path[:,2]<a.table_half_length+.51)&(abs(path[:,1])<.81)&
                (path[:,3]>(.84 if short_ball else .86))&(path[:,3]<1.58)]
    if not len(opts):
        return ORIGINAL(p,target,position,velocity,now,short_ball)
    req['spin_reading'] = Q.spin.observed(a.events,req['time_s'])
    brush = Q.spin.direction(a.card,k,req['target'],req['spin_reading'])
    if brush:
        req['brush'] = brush
    windows = opts[np.linspace(0,len(opts)-1,14).round().astype(int)]
    alt = np.array(target)
    alt[1] = -rng.uniform(1.38,1.56)
    alt[2] = rng.uniform(.92,1.04)
    alt[3] = rng.uniform(3.54,4.32)
    rows,drive,(pos,vel,w,c,quat) = Q.deep_proposals(p,windows,alt,depth,rng,brush)
    scores = H.coarse(pos,vel,w,alt,goal)
    good = (np.linalg.norm(drive,axis=1)<=P.LINEAR_SPEED)&(vel[:,1]<-.5)&np.isfinite(scores)
    good &= np.linalg.norm(c-position,axis=1)<=P.LINEAR_SPEED*rows[:,0]
    idx = np.flatnonzero(good)
    trajectory = P._short_trajectory if short_ball else P._trajectory
    note = dict(prior=prior,goal=goal,aim=alt.tolist(),depth=depth,verified=0,qualified=0,deep=0,large=0)
    req['low'] = note
    best = None
    for i in idx[np.argsort(scores[idx],kind='stable')[:640]]:
        if note['verified']>=64:
            break
        stroke = trajectory(now,rows[i,0],position,velocity,c[i],drive[i],quat[i],target)
        if stroke is None or not P._clears_table(stroke,a.table_half_length,a.table_half_width):
            continue
        if min(stroke.center[1],stroke.center[1]+.083*stroke.velocity[1])<.10:
            continue
        note['verified'] += 1
        start = np.searchsorted(path[:,0],stroke.eta-.035)
        raw = p.impact.verify_approach(path[start],stroke)
        if raw is None:
            continue
        flight = p.flight._window(*raw,-1,False,.98,min_y=-1.86)
        proof = S.certificate(p,flight)
        if proof is None:
            continue
        hit = S.bounce(p.flight,raw,half_width=a.table_half_width,half_length=a.table_half_length)
        if hit is None:
            continue
        note['qualified'] += 1
        post = p.flight.path(*raw,1,bounced=False,horizon=1.05)
        if not len(post):
            continue
        u = float(post[0,6])
        note['deep'] += int(hit[1]<=-1.10)
        note['large'] += int(prior-u>=1.)
        if prior-u<1.01:
            continue
        r = flight[np.argmin(abs(flight[:,2]-target[1]))]
        score = 22*abs(u-goal)+abs(r[1:4]-alt[:3])@[13.,8.,14.]+1.2*abs(-r[5]-alt[3])
        score += 1.5*abs(hit[1]+depth)
        info = {}
        if brush:
            info['signed_component'] = float(Q.B.projected(raw[1],raw[2],brush))
            score -= .05*info['signed_component']
        if best is None or score<best[0]:
            best = score,stroke,dict(eta_s=float(stroke.eta),strike_xyz=rows[i,1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(),expected_receive=r[1:7].tolist(),
                predicted_departure=raw[1].tolist(),predicted_departure_spin=raw[2].tolist(),
                reach_certificate=dict(proof,predicted_bounce=hit.tolist()),estimated_rise=u,
                previous_rise=prior,rise_goal=goal,**info)
    if best is None:
        return ORIGINAL(p,target,position,velocity,now,short_ball)
    note['selected'] = True
    req.update(family='depth',bounce_goal=depth)
    return best[1],dict(best[2],family='depth',windows=len(opts),qualified_candidates=note['qualified'])


@contextmanager
def enabled(a):
    with patch.multiple(R,PROFILE=PROFILE,coarse=H.coarse),patch.object(Q,'choose',choose),R.enabled(a) as p:
        yield p


def check_game(g):
    with patch.object(R,'PROFILE',PROFILE):
        R.check_game(g)


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',sys.modules[__name__]):
        yield


def design():
    d = ROOT/'online'
    d.mkdir(parents=True)
    src = ROOT.parent/'tt2220_flat_depth/online/protocol.json'
    p = _read(src)
    p['pins'].update(F.W.T.G.B.A.pins([Path(__file__),src,ROOT.parent/'tt2221_flat_audit/summary.json']))
    _write(d/'protocol.json',dict(p,source=str(src),method='TT2220 matched historical '
        'starts, initial online memory, 14 windows, up to 64 verified alternatives '
        'then TT2080 fallback. On the same depth draws after rise >=2.92, prioritize '
        'a signed fall of >=1.01 m/s instead of requiring simultaneous depth. '
        'Draw a shorter landing reference. Retain original request label for audit, '
        'report accepted substitutions separately from actual depth. Native reach '
        'and timed certificates unchanged. Count only paid returns, continue until '
        'arm failure. Compare to TT2220. No promotion.',
        gate='Require two actual large drops with timed certificates via substitutions, '
        'three actual deep, a high contact, half multi-change and >=99% replies.'))


def play(slot):
    with study():
        F.play('online',slot)


def witness():
    with study():
        F.witness('online')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
