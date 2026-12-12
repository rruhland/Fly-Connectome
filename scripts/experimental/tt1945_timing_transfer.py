"""Does starting the very same joint target schedule six controls earlier help?"""
from pathlib import Path
import sys
from time import process_time
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1943_active_practice as G, tt1784_whole_stroke as H
from .tt4_transfer_trial import _hash,_read,_write

P,C,B = G.P,G.C,H.B
ROOT = Path('artifacts/tt1945_timing_transfer')
PLAN = ROOT/'protocol.json'
ROLES = ['cold','warm','late']


def design():
    ROOT.mkdir()
    paths = [Path(m.__file__) for m in (C,H,H.A,B,H.D,B.H,B.H.C.A)]
    paths += [Path(__file__),C.DATA,C.PLAN,C.ROOT/'summary.json',G.DATA,G.ROOT/'index.json',
              B.DATA,B.ROOT/'summary.json',B.H.DATA,B.H.ROOT/'summary.json',B.H.C.S.R.MODEL]
    _write(PLAN,dict(pins=G.B.A.pins(paths),roles=ROLES,
        method='Eleven TT1940 prior earned faults. Replace the entire stroke '
        'at onset using TT1550 two reference knots. Compare 5 x 24 adaptive '
        'teacher proposals as TT1784 with and without previous lessons and '
        'with lessons but starting the same goal schedule six controls later. '
        'The late version retains onset vision and identical goal times, '
        'but uses the ordinary encoder and reference after six controls. '
        'Each comparison uses matched random innovations. First trial in '
        'warm and late is the nearest earlier success. Measure coverage after '
        '24 and 120 trials, and 16 perturbations on final choice. Historical '
        'only. The five cases unsolved in TT1943 prompted the test.',
        gate='Require two more wins with warm than cold at 24 for sample '
        'advantage, and two more with warm than late at 120 for timing. '
        'Report the entire original cohort as well as the five gaps.'))


def motion(x,ref,limits,coef,z,offset):
    # Generate the same goals as TT1550, without issuing any command before
    # offset. At entry the original player has already supplied that prefix.
    dt = (-1.53-x[1])/x[4]
    side = x[0]+x[3]*dt
    sign = 1 if side<0 else -1
    pan = np.arctan2(abs(side),1.53+coef[1,0])
    center = np.pi/2-np.arctan2(*coef[-2:,1][::-1])
    stride,lo,hi = limits[:,:5]
    eta = np.clip(round(60*dt),7,28)
    z = np.atleast_2d(z)
    end = [sign*pan,lo[1],lo[2]+.09,1.,center-sign*pan*.8]+z[:,:5]*[.22*sign,.16,.23,.34,.25*sign]
    start = end+z[:,5:]*[.33*sign,.19,.23,.36,.28*sign]
    u = np.zeros((len(z),32,5))
    target = np.broadcast_to(ref[:5],start.shape).copy()
    for i in range(offset,eta+3):
        f = np.clip((i+1-.52*eta)/(.48*eta),0.,1.)
        goal = np.clip((1-f)*start+f*end,lo,hi)
        u[:,i-offset] = np.clip((goal-target)/stride,-.8,.8)
        target += u[:,i-offset]*stride
    return u


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(k))==h for k,h in _read(PLAN)['pins'].items())
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    coef = B.H.C.S.R.Arm().coef
    train = H.bank(m)
    with np.load(G.DATA) as d:
        solved = d['legal'].any(1)
    start = process_time()
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        cases = list(C.load(m,0))
        late = list(C.load(m,6))
        for i,(item,other) in enumerate(zip(cases,late,strict=True)):
            r,pt,w,c,l = item
            if r['paid'] or i%2!=slot:
                continue
            assert r['prefix']==other[0]['prefix']==_read(G.ROOT/'index.json')['rows'][i]['prefix']
            assert all(v['launch']!=r['launch'] and v['release']!=H.A.A.finger(pt['shot']) for v in train)
            t = w['ticks'][0]
            rng = np.random.default_rng(19451212+i)
            params,ids = H.A.proposals(t,train,coef,rng)
            noise = rng.normal(size=(H.ROUNDS,H.N,10))
            probe = np.vstack([np.zeros(10),rng.normal(0,.04,(16,10))])
            np.testing.assert_array_equal(motion(t['x'],t['ref'],m.limits,coef,params,0),
                                        B.motion(t['x'],t['ref'],m.limits,coef,params))
            out = {}
            for name in ROLES:
                off = 6 if name=='late' else 0
                cut,latch = other[3:] if off else (c,l)
                def score(z):
                    u = motion(t['x'],w['ticks'][off]['ref'],m.limits,coef,z,off)
                    return H.D.score(a,sim,cut,latch,u)
                out[name] = H.practice(score,None if name=='cold' else params[H.A.N:],noise,probe)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],sources=ids,
                             gap=not bool(solved[i]),**out))
            print(r['launch'],[out[k]['first'] for k in ROLES],round(process_time()-start,1),flush=True)
    _write(ROOT/f'part-{slot}.json',dict(protocol=_hash(PLAN),rows=rows,cpu=process_time()-start))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
