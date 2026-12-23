"""CL737. Offline constrained control authority test, inaccessible to the player."""
import json
import math
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from . import first_repeat as old, exposure_play as play, exposure_score as score
from .departure import Account

ROOT = Path('artifacts/cl737_crossing_room')
ROLES = ('original', 'cue', 'label', 'opening', 'speed')
TICK = 360/4096
LIMIT = 34*TICK
G = 9.81
GAIN = np.asarray(json.loads((ROOT.parent/'cl696_desk_response/results.json').read_text())['gain'])
LEVER = np.deg2rad([-.282784, -.309566, -.237982])


def kernels(age, world, swap):
    """Local pitch (deg) and face speed (m/s) per 1 degree step, by exchange age.

    Each linear encoder ramp starts at an integer plus 0.96. Superpose the
    damped velocity response to changes of base velocity at those knots.
    """
    response = GAIN[[1, 0, 2] if swap else [0, 1, 2]]
    steps = response/response[:, -1:]
    rates = np.diff(steps, axis=1, prepend=0.)*30
    changes = np.diff(rates, axis=1, prepend=0., append=0.)
    age = np.asarray(age).reshape(-1, 1)-.96-np.arange(changes.shape[1])
    dt = np.maximum(age, 0.)/30
    w, d = world.flex.omega, world.flex.decay
    decay = np.exp(-d*dt)*(np.cos(w*dt)-d/w*np.sin(w*dt))
    return dt @ changes.T, ((age > 0)*(1-world.rig.blade_gain*decay)) @ changes.T * LEVER


def bounded(u, desired):
    target = np.floor(desired/TICK+.5)*TICK
    return np.clip(np.clip(target, u-8*TICK, u+8*TICK), -LIMIT, LIMIT)


def solve(world, swap, history, available, speed_only):
    """Use the actual ball after the last contact and the nominal response."""
    u = np.asarray(history)[:, 1:4]
    v = world.velocity[2]
    z = world.ball[2]-.026
    incoming = math.sqrt(max(v*v+2*G*z, 0.))
    duration = (incoming+v)/G
    n = min(math.ceil(duration*30), available)
    if n < 1:
        return [], {}
    outgoing = math.sqrt(2*G*.16)
    speed = (outgoing-incoming*world.elasticity)/(1+world.elasticity)
    vy = world.velocity[1]
    y = world.ball[1]+duration*vy
    pitch = np.rad2deg((-vy-y*G/(2*outgoing))/(outgoing+incoming))
    j = len(u)
    tilt, lift = kernels(duration*30+j-np.arange(j+n), world, swap)
    # Each decision is a joint increment. Influence includes the earlier
    # issued sequence, even when the current observation looks stationary.
    prefix = np.diff(u, axis=0, prepend=0.)
    offsets = [(a[:j]*prefix).sum() for a in (tilt, lift)]
    A = np.vstack([a[j:].ravel() for a in (tilt, lift)])
    b = np.array([pitch, speed])-offsets
    weights = np.asarray([0. if speed_only else 1/.8, 1/.04])
    # Penalize step acceleration and effort, and retain useful travel.
    eye = np.eye(3*n)
    total = np.kron(np.tril(np.ones((n,n))), np.eye(3))
    change = eye-np.eye(3*n, k=-3)
    matrix = np.vstack([weights[:, None]*A, .36*change, .15*eye, .25*total[-3:]])
    target = np.r_[weights*b, .36*prefix[-1], np.zeros(6*n-3), -.25*u[-1]]
    prev = np.tile(u[-1], n)
    limits = LinearConstraint(total, -LIMIT-prev, LIMIT-prev)
    def loss(x):
        residual = matrix @ x-target
        return .5*residual @ residual, matrix.T @ residual
    fit = minimize(loss, np.zeros(3*n), jac=True, method='SLSQP',
                   bounds=[(-8*TICK, 8*TICK)]*(3*n), constraints=limits,
                   options=dict(maxiter=120, ftol=1.e-6))
    if not fit.success:
        raise ValueError(fit.message)
    targets = (prev+total @ fit.x).reshape(n, 3)
    return list(targets), dict(n=n, lead=duration, requested=[pitch, speed],
                               pending=offsets, predicted=(A @ fit.x+offsets).tolist())


def start(row, role):
    if role == 'original':
        return None
    for j, r in enumerate(row['trace']):
        e = r['effect']
        if role == 'opening':
            found = r['opening']
        elif role == 'label':
            found = e['n'] == 2 and e['label']
        else:
            found = e['cue'] and e['cue']['n'] == 1
        if found:
            return j


def trial(row, role, step):
    rig = old.rig_for(row['mode'], row['flex'])[0]
    world = Account(rig, row['seed'], 'drop')
    if row['swap']:
        world.flex.omega *= 1.27
    commands, trace, plans = [], [], []
    ask = start(row, role)
    first = 1 if role == 'opening' else 2
    count = 0
    stop = next((j for j,r in enumerate(row['trace']) if r['stopped']), len(row['trace']))
    init = dict(swap=row['swap'], sign=row['sign'])
    for j, r in enumerate(row['trace']):
        cmd = np.array(r['issued'])
        if j >= stop:
            cmd = commands[-1].copy()
        elif ask is not None and j >= ask and first <= len(world.hits) < 4 and world.end is None:
            assert r['started']
            if count != len(world.hits):
                count = len(world.hits)
                targets, info = solve(world, row['swap'], commands, stop-j, role == 'speed')
                plans.append(dict(j=j, contact=count+1, **info))
            cmd[1:4] = targets.pop(0) if targets else commands[-1][1:4]
        cmd = bounded(commands[-1] if j else np.zeros(5), cmd)
        assert np.array_equal(cmd[[0, 4]], np.array(r['issued'])[[0, 4]])
        result = step(init if not j else None, cmd.tolist())
        commands.append(cmd)
        world.advance(r['i'], result.pop('steps'))
        trace.append({**r, **result})
        if role == 'original':
            assert r['issued'] == result['issued'] and r['measured'] == result['measured']
    if role == 'original':
        assert world.hits == row['contacts'] and world.end == row['end']
    changed = next((j for j,(x,y) in enumerate(zip(row['trace'], trace, strict=True))
                    if x['issued'] != y['issued']), None)
    if changed is not None:
        assert changed >= ask and changed < stop
        assert (changed-15)/30 >= row['contacts'][first-1]['time']-1.e-9
    data = score.evaluate(dict(row, trace=trace, role=role, contacts=world.hits, end=world.end))
    del data['predictions_ms']  # no optical predictions on the divergent path
    data["active"] = list(map(bool, data["active"]))
    lead = None
    if changed is not None and len(row['contacts']) >= 3:
        lead = (row['contacts'][2]['time']-(changed-15)/30)*1000
    return dict(data, sign=row['sign'], swap=row['swap'], plans=plans, changed=changed,
                lead=lead, pitch=[np.rad2deg(e['normal'][1]) for e in world.events if not e['miss']],
                shaft=[1000*h['outgoing'][1] for h in world.hits],
                commands=np.asarray(commands).tolist())


def run(i):
    t = process_time()
    records = []
    with play.engine('crossing_room') as step:
        for row in play.read(old.ROOT/f'part-{i}.json.gz'):
            if row['role'] == 'early':
                records.extend(trial(row, k, step) for k in ROLES)
    play.save(ROOT/f'part-{i}.json.gz', records)
    print('CPU', process_time()-t)


if __name__ == '__main__':
    run(int(sys.argv[1]))
