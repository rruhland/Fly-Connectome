"""Request and verify deep bounces and high arcs from a reactive far paddle."""
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from . import tt2057_wide_guard as guard

spin = guard.N.spin
B,S,P = spin.B,spin.S,spin.plant
BASE = spin.C.draw
PROFILE = 'tt2080-bounce-depth-v1'
SEED = 20801212


def request(card,leg,previous):
    if not leg:
        return 'regular'
    # A preceding ball that bounced past the line need not have a crossing.
    rng = np.random.default_rng([int(card['reply_seed']),leg,SEED])
    r = rng.random()
    if r<(.33 if previous else .08):
        return 'depth'
    if r<(.52 if previous else .32):
        return 'arc'
    return 'regular'


def draw(card,leg,previous,ball=None,incoming=None):
    goal = BASE(card,leg,previous,ball,incoming)
    kind = request(card,leg,previous)
    if kind=='regular':
        return goal
    rng = np.random.default_rng([int(card['reply_seed']),leg,SEED,1])
    side = np.sign(goal[0])
    if kind=='depth':
        return [float(side*rng.uniform(.03,.28)),-rng.uniform(1.585,1.665),
                rng.uniform(.975,1.09),rng.uniform(3.35,4.56)]
    return [float(side*rng.uniform(.035,.235)),-rng.uniform(1.21,1.39),
            rng.uniform(1.27,1.355),rng.uniform(2.4,3.35)]


def deep_proposals(p,windows,target,depth,rng,brush):
    rows = np.repeat(windows,len(S.SAMPLES),axis=0)
    u = (S.SAMPLES[None,:,:]+rng.uniform(size=(len(windows),1,7)))%1.
    speed,length,loft,angle,punch,rub,slide = u.reshape(-1,7).T
    xyz,v = rows[:,1:4],rows[:,4:7]
    span = xyz[:,1]-target[1]
    pace = (target[3]+1.75*(speed-.5))*np.exp(P.DRAG*span)/.935
    distance = xyz[:,1]+depth+.38*(length-.5)
    rate = P.DRAG*pace
    t = np.expm1(P.DRAG*distance)/rate
    rise = (P.TABLE_TOP-xyz[:,2]+9.81*t/rate)*rate/-np.expm1(-rate*t)-9.81/rate
    delta = np.c_[(target[0]-xyz[:,0])*pace/span,-pace,rise]-v
    size = np.linalg.norm(delta,axis=1)
    axis = delta/size[:,None]
    yaw = np.arctan2(axis[:,0],-axis[:,1])+.19*(angle-.5)
    pitch = np.arcsin(axis[:,2])+.25*(loft-.43)
    normal = np.c_[np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)]
    vertical = np.c_[-np.sin(yaw)*np.sin(pitch),np.cos(yaw)*np.sin(pitch),np.cos(pitch)]
    lateral = np.c_[np.cos(yaw),np.sin(yaw),np.zeros(len(yaw))]
    force = np.clip(np.sum(v*normal,axis=1)+size/1.82+1.24*(punch-.5),-2.,2.94)
    shear = 2.35*rub-.46
    side = 1.4*slide-.7
    if brush=='back':
        shear *= -1
    if brush in ('side+','side-'):
        side += .65 if brush=='side+' else -.65
    drive = force[:,None]*normal+shear[:,None]*vertical+side[:,None]*lateral
    return rows,drive,p.impact.solve(rows,normal,drive)


def rank(pos,vel,w,target,depth):
    # Approximate only the order for checking physically reachable paddle strokes.
    # All accepted departures still need native bounce and timed reach checks.
    score = B.search.rank(pos,vel,w,target)
    if depth is not None:
        x,v,spin0 = pos.copy(),vel.copy(),w.copy()
        dt = .018
        landing = np.full(len(x),np.nan)
        for _ in range(54):
            a = -P.DRAG*np.linalg.norm(v,axis=1,keepdims=True)*v + P.LIFT*np.cross(spin0,v)
            a[:,2] -= 9.81
            new = x+dt*v+.5*dt*dt*a
            i = (x[:,2]>=P.TABLE_TOP)&(new[:,2]<P.TABLE_TOP)
            t = (x[i,2]-P.TABLE_TOP)/(x[i,2]-new[i,2])
            landing[i] = -(x[i,1]+t*(new[i,1]-x[i,1]))
            v += dt*a
            x = new
            spin0 *= 1.-.18*dt
        score += 30*np.abs(np.nan_to_num(landing)-depth)
    return score


def choose(p,target,position,velocity,now,short_ball):
    a = p.arena
    req = p.requests[-1]
    leg = req['leg']
    kind = request(a.card,leg,a.crossings.get(leg))
    if kind=='regular':
        return spin.choose(p,target,position,velocity,now,short_ball)
    if 'spin_reading' not in req:
        req['spin_reading'] = spin.observed(a.events,req['time_s'])
    brush = spin.direction(a.card,leg,req['target'],req['spin_reading'])
    if brush:
        req['brush'] = brush
    rng = np.random.default_rng([int(a.card['reply_seed']),leg,SEED,2])
    depth = rng.uniform(1.145,1.28) if kind=='depth' else None
    req.update(family=kind,bounce_goal=depth)
    path = p.flight.path(a.ball,a.velocity,a.spin,-1,bounced=a._received_bounce,horizon=1.16)
    options = path[(path[:,0]>=.12)&(path[:,2]>(.23 if short_ball else .51))&
                   (path[:,2]<a.table_half_length+.51)&(abs(path[:,1])<.81)&
                   (path[:,3]>(.84 if short_ball else .86))&(path[:,3]<1.58)]
    note = dict(windows=len(options),family=kind,verified=0,qualified_candidates=0)
    if not len(options):
        return None,note
    windows = options[np.linspace(0,len(options)-1,14).round().astype(int)]
    if depth is not None:
        proposed = deep_proposals(p,windows,target,depth,rng,brush)
    else:
        proposed = B.proposals(p,windows,target,brush) if brush else S.proposals(p,windows,target)
    rows,drive,(pos,vel,w,c,quat) = proposed
    scores = rank(pos,vel,w,target,depth)
    possible = (np.linalg.norm(drive,axis=1)<=P.LINEAR_SPEED)&(vel[:,1]<-.5)&np.isfinite(scores)
    possible &= np.linalg.norm(c-position,axis=1)<=P.LINEAR_SPEED*rows[:,0]
    idx = np.flatnonzero(possible)
    trajectory = P._short_trajectory if short_ball else P._trajectory
    best = None
    for i in idx[np.argsort(scores[idx],kind='stable')[:480]]:
        if note['verified']>=52:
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
        r = flight[np.argmin(abs(flight[:,2]-target[1]))]
        score = abs(r[1:4]-target[:3])@[15.,8.,36.]+1.5*abs(-r[5]-target[3])
        if depth is not None:
            score += 80*abs(hit[1]+depth)
        info = {}
        if brush:
            info['signed_component'] = float(B.projected(raw[1],raw[2],brush))
            score -= .05*info['signed_component']
        note['qualified_candidates'] += 1
        if best is None or score<best[0]:
            best = score,stroke,dict(eta_s=float(stroke.eta),strike_xyz=rows[i,1:4].tolist(),
                blade_velocity=stroke.velocity.tolist(),expected_receive=r[1:7].tolist(),
                predicted_departure=raw[1].tolist(),predicted_departure_spin=raw[2].tolist(),
                reach_certificate=dict(proof,predicted_bounce=hit.tolist()),**info)
    if best is None:
        stroke,record = B.search.base_search(p,target,position,velocity,now,short_ball)
        return stroke,dict(record,special_attempt=note)
    return best[1],dict(note,**best[2])


@contextmanager
def enabled(a):
    with guard.enabled(a) as p,patch.multiple(S,draw=draw,choose=choose,PROFILE=PROFILE):
        yield p


def check_game(game):
    with patch.multiple(spin,PROFILE=PROFILE),patch.object(spin.C,'draw',draw):
        spin.check_game(game)
