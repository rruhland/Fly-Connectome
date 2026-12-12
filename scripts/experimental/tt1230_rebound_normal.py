"""A one-step inverse of the transferred bounce model on fast, low returns."""
from copy import deepcopy
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import tt1067_return_skill as bounce, tt1210_rapid_onset as replay
from . import tt653_body_feedback as body
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path('artifacts/tt1230_rebound_normal')
PLAN = ROOT/'protocol.json'
S, O, T = replay.S, replay.O, replay.T
AT = 8
DURATION = 6


def eligible(x):
    return x is not None and x[4] <= -3.8 and x[2] <= .95 and -1.5 < x[1] < 0.


def rebound(v, n, e):
    """Nominal forward and rising stroke. Derivative is w.r.t. face normal."""
    approach = np.array([0., 1., .5])-v
    closing = approach@n
    return (v+(1+e)*closing*n,
            (1+e)*(closing*np.eye(3)+np.outer(n, approach)))


class Correction:
    def __init__(self, limits, gain):
        skill = bounce.KeepUp(limits, [0., 0., 0.], .1, 'frozen')
        self.e, self.arm = skill.e, skill.arm
        # Compile the small-signal effect of holding a drive increment for h
        # controls in closed loop. No forward simulation of the pending motion.
        a,b = body.dynamics(self.arm.motion)
        b = b*limits[0][:5]
        response = np.zeros((15, 5))
        self.response = {}
        for h in range(1, DURATION+1):
            response = (a-b@gain)@response + b
            self.response[h] = response[:5]

    def read(self, x, q):
        if not eligible(x):
            return None
        t = (-1.5-x[1])/x[4]
        h = int(np.clip(round(t*60), 1, DURATION))
        # A descending sample near the table can be one camera frame stale.
        v = np.array([x[3], x[4], abs(x[5])-9.81*t])
        n = -self.arm.pose(q)[0, 3:]
        predicted, derivative = rebound(v, n, self.e)
        deficit = max(0., 2.6-predicted[1])
        # Only attitude contributes to the predicted impulse change. Penalize
        # disturbing the contact center and the transverse exit component.
        j = self.arm.tangent(q)@self.response[h]
        dv = derivative@(-j[3:])
        matrix = np.vstack([j[:3],dv[:2]])/np.array([.01,.025,.01,.35,.5])[:,None]
        target = np.array([0., 0., 0., 0., deficit/.5])
        drive = np.linalg.solve(matrix.T@matrix+np.eye(5),matrix.T@target)
        drive /= max(1.,np.max(abs(drive))/.6)
        return dict(h=h, n=n.tolist(), predicted=predicted.tolist(), drive=drive.tolist())


class Select(T.Select):
    def step(self, j, x, q, prev, ref, limits):
        u = super().step(j,x,q,prev,ref,limits)
        if j == AT:
            self.note = self.m.correction.read(x,q)
        if AT <= j < AT+DURATION and self.note is not None:
            u = u.copy()
            u[:5] = np.clip(u[:5]+self.note['drive'], -.8, .8)
        return u


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    paths = [Path(m.__file__) for m in (replay,T,body,bounce,bounce.A,bounce.C,O)]
    paths.extend([Path(__file__),replay.PLAN,bounce.A.MODEL,bounce.C.MODEL])
    active = []
    for i,r in enumerate(_read(replay.PLAN)['rows']):
        w = _read(Path(r['path']))['points'][r['j']]['windows'][r['k']]
        if len(w['ticks'])>AT and eligible(w['ticks'][AT]['x']):
            active.append(i)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in paths},
        active=active,method='Historical TT1210 full non-opening cohorts after observing outcomes. '
        'At +8 if public y velocity <= -3.8, height <= .95 and y between -1.5 and zero, '
        'use the TT1067 frozen skill arm, TT1066 restitution, nominal blade velocity '
        '(0,1,.5) and a gravity projection to -1.5 m. Differentiate predicted outgoing '
        'velocity with respect to face normal. Single damped inverse using TT653 '
        'differential response to reduce deficit below +2.6 m/s forward. '
        'Hold the bounded increment for up to six controls in the current motion. '
        'Restore the same public state before each alternative. Re-render native '
        'observations and check all original active controls, incoming flight, '
        'contact, separation and award on the eligible sample. No online change. '
        'The other strokes use their original result. No fresh streak claim.',
        gate='Require two net extra TT1189 returns and no more than one loss, '
        'nonnegative net TT1187 and positive median paired exit y change. Otherwise stop.'))
    print('Eligible',active,flush=True)


def memory(g, r):
    mem = T.Memory('carry',g['start'])
    pt = g['points'][r['j']]
    for earlier in g['points'][:r['j']]:
        for c in earlier['credit']:
            mem.update(c['eligibility'],c['legal'])
    for c in pt['credit'][:r['k']]:
        mem.update(c['eligibility'],c['legal'])
    assert digest_json(mem.state()) == pt['windows'][r['k']]['memory']
    return mem


def edited(a,m,state,pt,r,mem):
    k = r['k']
    w = pt['windows'][k]
    wide,rig,stride,lo,hi = S.M.WORLD[0][1]
    saved,vision,cam,ref,pre = state
    O.load(a,saved)
    eye = O.A.roi.observer(rig,a.control_dt,False,wide)
    eye.base = deepcopy(vision,{id(rig):rig})
    eye.camera.prior = deepcopy(cam)
    prev = np.array(pre[-1]['q'])
    m.pre = pre
    move = Select(m,mem)
    tape,observed = [],[]
    active = True
    for j in range(170):
        q = a.joints.copy()
        u = np.zeros(6)
        if active:
            _,x,_,_,_ = eye.step(w['t']+j,wide,q)
            observed.append(dict(x=None if x is None else x.tolist(),q=q.tolist(),ref=ref.tolist()))
            if x is not None and x[4]>.85:
                active = False
            else:
                u = move.step(j,x,q,prev,ref,m.limits)
        tape.append(u.tolist())
        end,cap,info = O.advance(a,u)
        assert not cap
        ref = np.clip(ref+stride*u,lo,hi)
        prev = q
        if end or any(e['kind']=='legal_return' and e['side']==1 for e in info['events']):
            break
    offers = O.rally_outcomes(a.events)
    assert len(offers)==k+1 and offers[-1]['reward'] is not None
    d = a.point_placements()['delivered'][k]
    assert O.A.receipts.arrival(a.events,d)==O.A.receipts.arrival(pt['events'],pt['placements']['delivered'][k])
    h = d['near_contact']
    separation = next((e for e in a.events if e['step']>=w['t'] and
                       e['kind']=='separation' and e.get('collider')=='learner_racket'),None)
    return dict(legal=offers[-1]['legal'], contact=None if not h else h['step']-w['t'],
                exit=None if not separation else separation['velocity'][1],
                events=digest_json(a.events),tape=tape,observed=observed,note=move.note)


def path(i):
    return ROOT/f'case-{i:02}.json.gz'


def run():
    plan = _read(PLAN)
    source = _read(replay.PLAN)
    for p in (plan,source):
        assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    S.C.worker([3])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = T.motor('prior')
    m.correction = Correction(m.limits,m.actor.gain)
    for i in plan['active']:
        if path(i).exists():
            continue
        start = process_time()
        r = dict(source['rows'][i],offsets=[0])
        g = _read(Path(r['path']))
        pt = g['points'][r['j']]
        w = pt['windows'][r['k']]
        partner = replay.B.S if r['panel']==1189 else replay.N.S
        with T.course(a),partner.enabled(a),S.C.NEAR.local.partner.enabled([]):
            state = replay.setup(a,pt,w,0)
            base = replay.branch(a,m,state,pt,r,0,memory(g,r))
            assert all(base[k]==r[k] for k in ('contact','exit'))
            test = edited(a,m,state,pt,r,memory(g,r))
        assert base['observed'][:AT+1]==test['observed'][:AT+1]==w['ticks'][:AT+1]
        assert base['tape'][:AT]==test['tape'][:AT]
        _write(path(i),dict(protocol=_hash(PLAN),row=i,base=base,test=test,cpu=process_time()-start))
        print(i,[(z['legal'],z['exit']) for z in (base,test)],flush=True)
    report()


def report():
    plan = _read(PLAN)
    files,results,delta = {},[],[]
    cpu = 0.
    for panel in (1189,1187):
        scores = []
        for i,r in enumerate(_read(replay.PLAN)['rows']):
            if r['panel']!=panel:
                continue
            before = after = r['paid']
            if i in plan['active']:
                z = _read(path(i))
                assert z['protocol']==_hash(PLAN) and z['row']==i and z['base']['legal']==before
                files[path(i).name] = _hash(path(i))
                cpu += z['cpu']
                after = z['test']['legal']
                if None not in (z['test']['exit'],z['base']['exit']):
                    delta.append(z['test']['exit']-z['base']['exit'])
            scores.append((before,after))
        x,y = np.array(scores).T
        results.append(dict(panel=panel,n=len(x),legal=[int(x.sum()),int(y.sum())],
                            gains=int((~x&y).sum()),losses=int((x&~y).sum())))
    x,y = results
    median = float(np.median(delta))
    advance = x['gains']-x['losses']>=2 and x['losses']<=1 and y['gains']>=y['losses'] and median>0.
    print(results,median,advance)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,results=results,
        pairs=len(delta),median_delta=median,cpu=cpu,advance=advance))


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()
