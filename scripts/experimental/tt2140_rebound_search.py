"""Try for large vertical changes before discarding physically valid rebound options."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2111_rebound_audit as A
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2140_rebound_search')
V,Q,F = A.R.V,A.R.Q,A.R.F
P,S,B = Q.P,Q.S,Q.B
PROFILE = 'tt2140-vertical-v1'


def coarse(pos,vel,spin,goal,rise):
    """TT1225 approximation with the downward speed at table height in the loss."""
    x,v,w = (a.copy() for a in (pos,vel,spin))
    dt = .016
    n = len(x)
    net,hit = np.zeros((2,n),bool)
    scores = np.full(n,np.inf)
    upward = np.zeros(n)
    for _ in range(66):
        a = -P.DRAG*np.linalg.norm(v,axis=1,keepdims=True)*v+P.LIFT*np.cross(w,v)
        a[:,2] -= 9.81
        y = x+dt*(v+.5*dt*a)
        v += dt*a
        net |= (x[:,1]>=0)&(y[:,1]<0)&(y[:,2]>P.NET_TOP)
        new = (x[:,2]>=P.TABLE_TOP)&(y[:,2]<P.TABLE_TOP)&(y[:,1]<-.1)&(y[:,1]>-1.35)&~hit
        hit |= new
        if np.any(new):
            y[new,2] = 2*P.TABLE_TOP-y[new,2]
            slip = v[new,:2]-P.BALL_RADIUS*w[new][:,[1,0]]*[1.,-1.]
            impulse = np.minimum(.24,-.335*v[new,2]/np.maximum(.01,np.linalg.norm(slip,axis=1)))
            v[new,:2] -= impulse[:,None]*slip
            v[new,2] *= -.88
            upward[new] = v[new,2]
        ix = net&hit&(x[:,1]>-1.48)&(y[:,1]<=-1.48)&(y[:,2]>.84)&(y[:,2]<1.46)
        if np.any(ix):
            scores[ix] = (8*abs(y[ix,0]-goal[0])+3*abs(y[ix,2]-goal[2])+
                          .4*abs(v[ix,1]+goal[3])+7*abs(upward[ix]-rise))
        x = y
        w *= 1.-.18*dt
    return scores


def aim(card,k,prior,kind):
    if kind=='arc':
        return np.random.default_rng([int(card['reply_seed']),k,A.R.SEED]).uniform(3.66,4.)
    return V.aim(card,k,prior)


def choose(p,target,position,velocity,now,short_ball):
    a = p.arena
    req = p.requests[-1]
    k = req['leg']
    kind = Q.request(a.card,k,a.crossings.get(k))
    if kind=='depth':
        return Q.choose(p,target,position,velocity,now,short_ball)
    prior = V.previous(a.events,req['time_s'])
    rise = aim(a.card,k,prior,kind)
    req['spin_reading'] = Q.spin.observed(a.events,req['time_s'])
    brush = Q.spin.direction(a.card,k,req['target'],req['spin_reading'])
    if brush:
        req['brush'] = brush
    path = p.flight.path(a.ball,a.velocity,a.spin,-1,bounced=a._received_bounce,horizon=1.16)
    options = path[(path[:,0]>=.12)&(path[:,2]>(.23 if short_ball else .51))&
                   (path[:,2]<a.table_half_length+.51)&(abs(path[:,1])<.81)&
                   (path[:,3]>(.84 if short_ball else .86))&(path[:,3]<1.58)]
    if not len(options):
        return Q.choose(p,target,position,velocity,now,short_ball)
    windows = options[np.linspace(0,len(options)-1,14).round().astype(int)]
    # Use a slower flight to reach higher rebounds, before the coarse screen.
    goal = np.array(target)
    goal[3] = .25*goal[3]+.75*(2.45 if rise>2.6 else 4.65)
    proposal = B.proposals(p,windows,goal,brush) if brush else S.proposals(p,windows,goal)
    rows,drive,(pos,vel,w,c,quat) = proposal
    scores = coarse(pos,vel,w,target,rise)
    good = (np.linalg.norm(drive,axis=1)<=P.LINEAR_SPEED)&(vel[:,1]<-.5)&np.isfinite(scores)
    good &= np.linalg.norm(c-position,axis=1)<=P.LINEAR_SPEED*rows[:,0]
    idx = np.flatnonzero(good)
    trajectory = P._short_trajectory if short_ball else P._trajectory
    note = dict(possible=len(idx),verified=0,impact=0,bounce=0,qualified=0,
                available=0,reachable=0,prior=prior,goal=rise)
    req['rebound'] = note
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
        note['impact'] += 1
        hit = S.bounce(p.flight,raw,half_width=a.table_half_width,half_length=a.table_half_length)
        if hit is None:
            continue
        post = p.flight.path(*raw,1,bounced=False,horizon=1.05)
        if not len(post):
            continue
        u = float(post[0,6])
        note['bounce'] += 1
        note['available'] += int(abs(prior-u)>=1)
        flight = p.flight._window(*raw,-1,False,.98,min_y=-1.86)
        proof = S.certificate(p,flight)
        if proof is None:
            continue
        note['qualified'] += 1
        note['reachable'] += int(abs(prior-u)>=1)
        r = flight[np.argmin(abs(flight[:,2]-target[1]))]
        score = 38*abs(u-rise)+abs(r[1:4]-target[:3])@[16.,8.,12.]+2.5*abs(-r[5]-target[3])
        info = {}
        if brush:
            info['signed_component'] = float(B.projected(raw[1],raw[2],brush))
            score -= .08*info['signed_component']
        if best is None or score<best[0]:
            best = score,stroke,dict(eta_s=float(stroke.eta),strike_xyz=rows[i,1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(),expected_receive=r[1:7].tolist(),
                predicted_departure=raw[1].tolist(),predicted_departure_spin=raw[2].tolist(),
                reach_certificate=dict(proof,predicted_bounce=hit.tolist()),estimated_rise=u,
                previous_rise=prior,rise_goal=rise,**info)
    if best is None:
        return Q.choose(p,target,position,velocity,now,short_ball)
    req['family'] = kind
    return best[1],dict(best[2],family=kind,windows=len(options),qualified_candidates=note['qualified'])


@contextmanager
def enabled(a):
    with Q.enabled(a) as p,patch.multiple(S,choose=choose,PROFILE=PROFILE):
        yield p


def check_game(g):
    with patch.object(Q,'PROFILE',PROFILE):
        Q.check_game(g)
    for p in g['points']:
        for r in p['placements']['requested'][1:]:
            if 'rebound' in r:
                n = r['rebound']
                assert n['prior']==V.previous(p['events'],r['time_s'])
                assert n['goal']==aim(p['card'],r['leg'],n['prior'],r.get('family','regular')) or not n['qualified']


@contextmanager
def study():
    with patch.object(F,'ROOT',ROOT),patch.object(F.L.G.L.O,'S',sys.modules[__name__]):
        yield


def design():
    d = ROOT/'online'
    d.mkdir(parents=True)
    src = A.R.ROOT/'online/protocol.json'
    p = _read(src)
    p['pins'].update(F.W.T.G.B.A.pins([Path(__file__),src,A.ROOT/'summary.json',Path(A.__file__)]))
    _write(d/'protocol.json',dict(p,source=str(src),
        method='Same TT2110 draws, full games and gate. For nondeep replies use '
        'a pace bias and rank proposals for rebound before costly verification. '
        'Measure physical bounces and exact timed certificates, and count '
        'options with large vertical changes before and after certification. '
        'Keep TT2080 fallback, depth and serve behavior.'))


def play(slot):
    with study():
        F.play('online',slot)


def witness():
    with study():
        F.witness('online')


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
