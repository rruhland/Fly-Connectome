"""Learn a single posture for the rest of the stroke from successful contacts."""
from pathlib import Path
from time import process_time
import sys

import numpy as np
from . import tt1546_early_alert as A, tt1540_after_six as H
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1630_equilibrium')
PLAN = ROOT/'protocol.json'
D, P = H.D, H.P
LEADS = [-2., 0., 2., 4., 6.]
ROLES = ['prior','hold','body']+[f'lead{v:g}' for v in LEADS]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (A,A.A,A.R,H,D,P,P.E)]
    files += [Path(__file__),A.PLAN,P.V.C.L.F.CPP]
    for src in (D,H):
        files += [src.PLAN,src.DATA,src.ROOT/'summary.json']
        files += [Path(r['f']) for r in _read(src.ROOT/'summary.json')['rows']]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        center=_read(A.PLAN)['center'],roles=ROLES,method='At +6, replace the rest of the '
        'stroke with a single equilibrium. Learn from successful TT1430 mirrored joint '
        'angles and angular increments before contact. Predict using a linear ridge '
        'readout of camera and body. Compare constant leads, holding reference and '
        'body alone. Exclude held launch and measured release. Select one lead '
        'by overall legal count on mixed, then compare acting on predicted incumbent '
        'faults to acting always, shuffled alerts, and body alone on TT1540. Historical '
        'isolated physical returns. No use of future cues, event times or court state in play.',
        gate='On all 40 TT1540 approaches require at least two net gains and at most '
        'one displaced win under the alert. Beat shuffled alert and body-only alert.'))


def predict(x,y,t):
    mean = x.mean(0)
    centered = x-mean
    w = np.linalg.solve(centered.T@centered+2.*np.eye(x.shape[1]),centered.T@y)
    return y.mean(0)+(t-mean)@w


def readout(train, early, sign, center):
    wins = [r for r in train if r['paid']]
    x = np.array([r['early'] for r in wins])
    y = np.array([r['label'] for r in wins])
    body = predict(x[:,5:],y,early[5:])
    full = predict(x,y,early)
    posture = np.array([body[:5]+2*body[5:]]+[full[:5]+v*full[5:] for v in LEADS])
    return A.A.fold(posture,sign,center)


def drive(ref,goal,limits):
    stride,lo,hi = limits[:,:5]
    target = np.clip(goal,lo,hi)
    now = np.broadcast_to(ref[:5],target.shape).copy()
    out = np.empty((len(goal),32,5))
    for i in range(32):
        out[:,i] = np.clip((target-now)/stride,-.8,.8)
        now += stride*out[:,i]
    return out


def example(r,pt,w,center,teach):
    _,early = A.key(w['ticks'][:7],center)
    sign = A.A.side(w['ticks'][0]['x'])
    label = None
    if teach and r['paid']:
        j = next(e['step']-w['t']-1 for e in pt['events']
                 if e['step']>w['t'] and e.get('collider')=='learner_racket')
        assert j >= 6
        prev,q = A.A.fold([w['ticks'][k]['q'] for k in (j-1,j)],sign,center)
        label = np.r_[q,q-prev].tolist()
    return dict(launch=r['launch'],prefix=r['prefix'],release=A.R.finger(pt['shot']),
                panel=r['panel'],family=r['family'],paid=r['paid'],fault=int(not r['paid']),
                early=early.tolist(),sign=sign,label=label)


def exclude(train,r):
    return [t for t in train if t['launch']!=r['launch'] and t['release']!=r['release']]


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    return dict(n=len(y),legal=y.sum(0).tolist(),saved=(y&~y[:,:1]).sum(0).tolist(),
                lost=(~y&y[:,:1]).sum(0).tolist(),possible=int(y.any(1).sum()))


def report(rows):
    mixed,held = rows[:82],rows[82:]
    assert len(held)==40
    assert {r['launch'] for r in mixed}.isdisjoint(t['launch'] for t in held)
    assert {r['release'] for r in mixed}.isdisjoint(t['release'] for t in held)
    chosen = 3+int(np.argmax(stats(mixed)['legal'][3:]))
    alert = np.array([r['alert']>.5 for r in held])
    shuffle = np.random.default_rng(16301212).permutation(alert)
    selected = [dict(legal=[r['legal'][i] for i in [0,chosen,chosen if a else 0,
                            chosen if b else 0,2 if a else 0]]) for r,a,b in zip(held,alert,shuffle)]
    score = stats(selected)
    v = score['legal']
    ok = v[2]>=v[0]+2 and score['lost'][2]<=1 and v[2]>max(v[3:])
    return dict(mixed=stats(mixed),transfer=stats(held),choice=ROLES[chosen],
                roles=['prior','always','alert','shuffled','body_alert'],policy=score,passed=ok)


def cases(m):
    for r,pt,w,c,latch in D.load(m,6):
        yield dict(r,exit=r['checks'][2]['exit']),pt,w,c,latch
    for r,c in H.load(m):
        pt = D.read(Path(r['f']))['points'][r['j']]
        yield r,pt,pt['windows'][r['k']],c,r['latch']


def run():
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([1])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    items = list(cases(m))
    rows = [example(r,pt,w,p['center'],i<82) for i,(r,pt,w,c,latch) in enumerate(items)]
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(items):
            t = rows[i]
            train = exclude(rows[:82],t)
            t['alert'] = A.predict(train,t)
            goals = readout(train,t['early'],t['sign'],p['center'])
            commands = drive(w['ticks'][6]['ref'],goals,m.limits)
            tape = D.tape(pt,w['t']+6)
            z = D.score(a,sim,c,latch,np.concatenate([[tape,np.zeros_like(tape)],commands]))
            assert z['legal'][0]==r['paid']
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['exit'],rtol=0,atol=1.e-7)
            t.update(legal=z['legal'].tolist(),hit=(z['approach'][:,18]>0).tolist(),
                     goals=goals.tolist(),exit=z['exit'][:,2:5].tolist())
            if i%20==0:
                print(i,round(process_time()-start,2),flush=True)
    result = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,result=result,cpu=process_time()-start))
    print(result)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()
