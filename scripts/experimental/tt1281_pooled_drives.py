"""Fit coordinated feedback strokes across fast approaches by repeated public-cue practice."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt1280_speed_practice as P
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1281_pooled_drives')
PLAN = ROOT/'protocol.json'
BASIS = np.zeros((32,2))
BASIS[:10] = np.cos(np.outer((np.arange(10)+.5)*np.pi/10,np.arange(2)))
GROUPS = ['left','low']


def group(onset,x):
    if not P.eligible(onset) or x is None or x[4]>=-.85:
        return None
    if x[0]<0.:
        return 'left'
    if x[2]<.88:
        return 'low'
    return None


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    src = _read(P.ROOT/'summary.json')
    files = [P.PLAN,P.ROOT/'summary.json',P.DATA,Path(P.__file__),Path(__file__)]
    assert src['fixture']==_hash(P.DATA)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        seed=12811212,method='Historical TT1189 earned replies, two visually chosen '
        'regions of high risk after looking at the four cohorts. At tick six '
        'commit the existing optical drive and add a shared ten-tick offset '
        'and time-varying term for the five actuators. Train with four '
        'populations, selecting across all training shots of the region, '
        'favor preserved wins and smaller edits. Direct joint feedback only '
        'at deployment. Compare with unedited early commitment, reversed '
        'edit, and unchanged original. Practice assignments use the same '
        'openings as TT1251 and TT1187. Split off repeated camera prefixes '
        'and report TT1255 separately. No prospective claims.',
        gate='Need two net gains in training and no prior loss per group. '
        'Advance to native test on at least two extra later shots saved, '
        'no more than one loss and better net than both control edits.'))


def cue(m,onset,x):
    # Always query the unextended earlier optical skill.
    m.policy.read(0,onset)
    m.policy.active = False
    d = np.zeros((32,5))
    d[:14] = m.policy.read(6,x)[0][6:20]
    return d


def evaluate(a,env,rows,z):
    result = []
    change = BASIS@z.reshape(-1,2,5)
    for r,c,d in rows:
        c.restore(a)
        with P.V.referee(r['latch']):
            y,cost,_ = P.V.C.teacher(env,d+change,c.args)
        result.append((y,cost))
    return tuple(np.array(k) for k in zip(*result))


def fit(a,env,rows,seed):
    rng = np.random.default_rng(seed)
    good = np.array([r['paid'] for r,_,_ in rows])
    keep = np.zeros((1,10))
    center = keep[0]
    cov = np.eye(10)*.24**2
    history = []
    for _ in range(4):
        delta = rng.normal(size=(12,10))@np.linalg.cholesky(cov).T
        z = np.vstack((keep,center+delta,center-delta))
        y,cost = evaluate(a,env,rows,z)
        failures = (~y).sum(0) + 1.5*(~y[good]).sum(0)
        loss = failures+.45*np.mean(np.minimum(cost,12.)/12,axis=0)+.02*(z*z).sum(1)
        order = np.argsort(loss,kind='stable')
        keep = z[order[:6]]
        history.append(dict(z=z.tolist(),y=y.tolist(),loss=loss.tolist(),winner=int(order[0])))
        center = keep.mean(0)
        cov = .45*cov+.55*np.cov(keep.T)+.03**2*np.eye(10)
    return keep[0],history


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    env = P.cache._env(a)
    m = P.T.motor('prior')
    rows = []
    for i,(r,c) in enumerate(P.load(m)):
        g = group(r['onset'],r['x'])
        if g is not None:
            rows.append((dict(r,index=i,group=g),c,cue(m,r['onset'],r['x'])))
    results,history = {},{}
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for j,g in enumerate(GROUPS):
            inputs = [s for s in rows if s[0]['group']==g]
            train = [s for s in inputs if s[0]['panel']==1189]
            z,h = fit(a,env,train,p['seed']+j)
            history[g] = h
            y,_ = evaluate(a,env,inputs,np.array([z*0.,z,-z]))
            test = []
            for (r,_,_),out in zip(inputs,y,strict=True):
                shared = any(r['source']==s[0]['source'] for s in train)
                test.append(dict(index=r['index'],panel=r['panel'],launch=r['launch'],
                    repeat=shared,legal=[r['paid'],*out.tolist()]))
            result = dict(z=z.tolist(),rows=test)
            results[g] = result
            for name,part in [('train',[r for r in test if r['panel']==1189]),
                              ('test',[r for r in test if not r['repeat']])]:
                values = np.asarray([r['legal'] for r in part])
                print(g,name,values.sum(0),values.astype(int).tolist(),round(process_time()-t,1),flush=True)
    _write(ROOT/'practice.json.gz',history)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),results=results,
           history=_hash(ROOT/'practice.json.gz'),cpu=process_time()-t))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
