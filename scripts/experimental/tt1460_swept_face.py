"""Can a moving face reference coordinate a complete replacement finish?"""
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.stats import qmc

from . import tt1430_mixed_cuts as D, tt1065_rotary_transfer as R, tt1155_practice_archive as A
from .tt4_transfer_trial import _hash, _read, _write

P = D.P
ROOT = Path('artifacts/tt1460_swept_face')
PLAN = ROOT/'protocol.json'


def parameters():
    u = qmc.Sobol(6, scramble=True, seed=14601212).random_base2(7)
    return qmc.scale(u, [-.08,.015,16.,0.,-.13,-.030], [.17,.075,34.,3.,.13,.030])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), D.PLAN, D.DATA, D.ROOT/'summary.json', R.MODEL,
             *[Path(mod.__file__) for mod in (A, D, R, D.B, P.E)]]
    files.extend(Path(r['f']) for r in _read(D.ROOT/'summary.json')['rows'])
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        params=parameters().tolist(), method='On all TT1430 fast wings keep the first eight '
        'controls. From packet 8 issue a coordinated pan, shoulder, elbow, bend and roll '
        'sweep using a moving face target and the TT1065 optical calibration. No later '
        'images or archived commands. Practice 128 Sobol strokes with shared parameters '
        'across wings. Leave each launch and physical release fingerprint out. Pick '
        'the stroke with most legal returns on remaining approaches, ties by index. '
        'Include the incumbent at index 0. Also compare weighting practice by similarity '
        'of camera and arm at control eight. Only legal outcomes used to rank strokes. '
        'Baseline episodes and camera packets inspected before design. Isolated pilot.',
        gate='Primary shared stroke must improve at least three net awards with at most '
        'two lost wins and no decline on either wing. Otherwise stop. Compare local '
        'selection and diagnostic union separately.'))


def packet(x, ref, coef):
    t = (-1.53-x[1])/x[4]
    cross = x[0]+x[3]*t
    side = -np.sign(cross)
    pan = np.arctan2(-cross,1.53+coef[1,0])
    return side, pan, 60*t


def finish(x, ref, limits, coef, params):
    """Same computation for one selected finish or a training batch."""
    side, pan, eta = packet(x,ref,coef)
    lead, speed, pitch, close, trim, elbow = np.atleast_2d(params).T
    stride, lo, hi = [v[:5] for v in limits]
    current = np.tile(ref[:5], (len(lead),1))
    start = current[0,2]
    out = np.zeros((len(lead),30,5))
    for k in range(12):
        phase = np.clip(k+3-eta, -4, 3)
        p = pan + side*(lead+speed*phase)
        e = np.clip(start+elbow*min(k+1,7),lo[2],hi[2])
        s = np.full(len(p),lo[1])
        angle = np.radians(pitch-close*phase)
        bend = np.arctan2(np.cos(p)*np.cos(angle),np.sin(angle))-np.pi-s-e
        roll = np.arccos(np.sin(p)*np.cos(angle))-np.arctan2(*coef[-2:,1][::-1])+side*trim
        goal = np.clip(np.column_stack([p,s,e,bend,roll]),lo,hi)
        out[:,k] = np.clip((goal-current)/stride,-.8,.8)
        current += out[:,k]*stride
    return out


def features(x, ref, coef):
    side, pan, eta = packet(x,ref,coef)
    return [abs(pan)/.2, eta/2, x[2]/.1, x[5]/1.5, x[4]/.5,
            (side*ref[0]-abs(pan))/.12, ref[2]/.15, ref[3]/.25]


def trial(a, sim, m, coef, params, r, pt, w, c, latch):
    x, ref = [w['ticks'][8][k] for k in ('x','ref')]
    assert x[4] < -1. and r['family']==D.B.family(w['ticks'][0]['x'])
    u = finish(x,ref,m.limits,coef,params)
    tape = D.tape(pt,w['t']+6)
    batch = np.tile(tape,(1+len(u),1,1))
    batch[1:,2:] = u
    z = D.score(a,sim,c,latch,batch)
    assert z['legal'][0]==r['paid']
    if r['touched']:
        np.testing.assert_allclose(z['exit'][0,2:5],r['checks'][2]['exit'],atol=1.e-7,rtol=0.)
    return dict(prefix=r['prefix'],launch=r['launch'],release=A.finger(pt['shot']),
                family=r['family'],features=features(x,ref,coef),legal=z['legal'].tolist())


def choose(rows, case):
    train = [r for r in rows if r['launch']!=case['launch'] and r['release']!=case['release']]
    y = np.array([r['legal'] for r in train])
    delta = np.array([r['features'] for r in train])-case['features']
    weight = np.exp(-np.sum(delta**2,axis=1)/8.)
    return [0,int(y.sum(0).argmax()),int((weight@y).argmax())]


def report(rows):
    picks = [choose(rows,r) for r in rows]
    y = np.array([r['legal'] for r in rows])
    b = np.take_along_axis(y,np.array(picks),axis=1)
    groups = {}
    for name in ('both','left','right'):
        mask = np.array([name=='both' or r['family']==name for r in rows])
        v = b[mask]
        groups[name] = dict(n=len(v),legal=v.sum(0).tolist(),
            saved=(v&~v[:,:1]).sum(0).tolist(),lost=(~v&v[:,:1]).sum(0).tolist(),
            union=int(y[mask].any(1).sum()))
    s = groups['both']
    ok = (s['saved'][1]-s['lost'][1]>=3 and s['lost'][1]<=2 and
          all(g['legal'][1]>=g['legal'][0] for g in groups.values()))
    return dict(picks=picks,groups=groups,passed=ok)


def run(slot):
    start = process_time()
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m, coef = P.T.motor('prior'), R.Arm().coef
    sim = P.cache._env(a).engine.predict
    rows = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for sample in D.load(m,6):
            if sample[0]['family']!='other':
                rows.append(trial(a,sim,m,coef,p['params'],*sample))
                if len(rows)%5==0:
                    print(len(rows),process_time()-start,flush=True)
    s = report(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,**s,cpu=process_time()-start))
    print(s)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
