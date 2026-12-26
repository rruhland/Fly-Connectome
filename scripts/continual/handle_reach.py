"""CL1456. Public lateral response and a separate assisted practice experiment."""
from hashlib import sha256
import json
from pathlib import Path
import resource

import numpy as np

ROOT = Path('artifacts/cl1456_handle_reach')
FIT = ROOT/'fit.json'
# 3.96 mm per shoulder degree vs -0.03 for pitch at the wrist.
# The local z tangent is -4.94 vs -4.15 mm/degree.
RIGID = np.array([24., 0., -28., 0., 0., 0., 0., 0., 0.])
HERE = Path(__file__)
UNIT = Path('tests/test_handle_reach.py')


def cpu():
    return sum(a.ru_utime+a.ru_stime for a in
               map(resource.getrusage, [resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN]))


def pins(files):
    return {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}


def read_arc(stream):
    """First two outbound marks after descent. No labels or prior pose needed."""
    last, falling, first = -np.inf, False, None
    for i, (now, active, marks) in enumerate(stream):
        for mark in marks:
            if not mark:
                continue
            t = mark['t']-.5
            if not last < t <= now+1e-8:
                raise ValueError('Out-of-order side exposure')
            gap, last = t-last, t
            if mark['vz'] < -.28:
                falling = True
            if not active:
                continue
            if first is None:
                if falling and mark['vz'] > .28:
                    first = mark
                continue
            if gap > .085 or gap <= .005:
                return
            z = mark['z']-.026
            v = (mark['z']-first['z'])/gap-4.905*gap
            d = v*v+19.62*z
            if d <= 0:
                return
            dt = (v+float(np.sqrt(d)))/9.81
            remaining = 30*(t-.040+dt-now)
            if 0 < remaining <= 14:
                y = mark['y']+dt*(mark['y']-first['y'])/gap
                return i, float(y), remaining
            return


def steer(weights, proposal, origin, stop, arc):
    """Independent direct responses, each using only current and past proposals."""
    tape = np.broadcast_to(proposal, (len(weights), *proposal.shape)).copy()
    if not arc:
        return tape
    cut, y, left = arc
    if not 1 <= cut < stop <= len(proposal) or not np.isfinite([y,left]).all():
        raise ValueError('Invalid response interval')
    amount = np.clip((abs(y)-.050)/.026, 0., 1.)
    if amount == 0:
        return tape
    sign = np.sign(y)
    intercept = amount*(sign*weights[:, :3]+weights[:, 3:6])
    slope = amount*sign*weights[:, 6:]
    low = np.maximum(-34, origin-34)
    high = np.minimum(34, origin+34)
    prev = tape[:,cut-1,1:4]
    for j in range(cut, stop):
        h = left-(j-cut)
        offset = (intercept+slope*np.clip((h-2)/3,-1.,1.))*np.clip(1+h/4,0.,1.)
        target = proposal[j,1:4]+np.rint(offset)
        prev = np.clip(target, np.maximum(low,prev-8), np.minimum(high,prev+8))
        tape[:,j,1:4] = prev
        if h <= -4 and (prev == proposal[j,1:4]).all():
            return tape
    tape[:,stop:,1:4] = prev[:,None]
    return tape


def costs(tape, start, stop):
    v = np.diff(tape[:,start-1:stop,1:4], axis=1)
    a = np.diff(v, axis=1, prepend=0)
    return np.column_stack([(a*a).mean((1,2)), abs(v).sum((1,2))/3])


def practice(old, where, row, rng):
    """Teacher-assisted training estimates, never used by the branch player."""
    case = old.sample(row,rng)
    if not case:
        return
    r, _, _, strength = case
    p = r['params'].copy()
    level = rng.uniform(.55,.86)
    j,t,ratio = r['update']
    moved = np.clip(ratio+level-p[109],.46,.92)
    p[109] = level
    p[-4] = rng.choice([-1.,1.])*rng.uniform(16.,36.)
    r = dict(r,params=p,update=(j,t+60/9.81*r['incoming']*(moved-ratio),moved))
    tape = old.timing.play(r)
    u = old.PRESSURE.internal(tape[None],p[111],strength)
    z = where(p,u)[0]
    if not z[1,3]:
        return
    cut = int(np.ceil(z[0,3]*30-p[107]+rng.uniform(2.,4.)))
    y = z[1,4]+rng.normal(0.,.014)
    left = z[1,3]*30-p[107]-cut+rng.normal(0.,.55)
    if abs(y) <= .050 or left <= 0 or not 1 <= cut < r['length']:
        return
    return p,tape,r['length'],(cut,y,left),strength


def score(old, test, where, cases, w):
    score = np.zeros(len(w))
    count = np.zeros(len(w),int)
    for p, tape, stop, cue, strength in cases:
        u = steer(w,tape,np.asarray(p[111:114]),stop,cue)
        applied = old.PRESSURE.internal(u,p[111],strength)
        speed,rise = test(p,applied,limit=3)[:,1,:2].T
        z = where(p,applied,limit=3)[:,1]
        radius = np.where(z[:,3]>0,np.hypot(z[:,2],z[:,4]),.20)
        powered = (speed>.05)&(rise>=.045)
        score += 2.*powered+(z[:,3]>0)*(radius<=.076)*.25
        score -= .035*(radius-radius[0])*1000 + .006*costs(u,1,stop)[:,0]
        count += powered
    return score/len(cases),count


def main():
    from . import gradual_drive as old, edge_axis as edge
    rows = old.model.motor.practice()
    rng = np.random.default_rng(145600)
    bank = [np.zeros_like(RIGID),RIGID]
    with old.fork.runtime() as test, edge.crossings() as where:
        def generate(n):
            return [case for _ in range(n) for r in rows
                    if (case:=practice(old,where,r,rng))]
        train = generate(5)
        print('Training examples',len(train),cpu(),flush=True)
        mean = RIGID.copy()
        scale = np.array([13.]*3+[6.]*3+[8.]*3)
        for _ in range(24):
            batch = [train[j] for j in rng.choice(len(train),18,replace=False)]
            w = mean+scale*rng.normal(size=(48,9))
            values,_ = score(old,test,where,batch,w)
            elite = w[np.argsort(-values,kind='stable')[:6]]
            mean = .25*mean+.75*elite.mean(0)
            scale = np.maximum(.5,.55*scale+.45*elite.std(0))
            bank.extend([mean,elite[0]])
        rng = np.random.default_rng(145601)
        check = generate(3)
        values,n = score(old,test,where,check,np.array(bank))
        best = int(np.argmax(values[2:]))+2
    files = {ROOT/'PROTOCOL.md',HERE,old.MODEL,old.timing.FILE,old.model.motor.early.data.DATA,
             old.model.motor.desk.DATA,old.fork.sim.CPP,old.fork.CONTACT,
             *[Path(m.__file__).relative_to(Path.cwd()) for m in
               (old,edge,old.fork,old.timing,old.model,old.model.body,old.model.body.practice,
                old.model.motor,old.PRESSURE)]}
    data = dict(weights=bank[best].tolist(),index=best,train=len(train),validation=len(check),
                seeds=[r['seed'] for r in rows],scores=values[[0,1,best]].tolist(),
                counts=n[[0,1,best]].tolist(),pins=pins(files),cpu=cpu())
    print(data['counts'],data['scores'],data['weights'],data['cpu'])
    FIT.write_text(json.dumps(data,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
