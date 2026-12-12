"""Recover whole approach trajectories from prior successful public histories."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri
from . import tt1430_mixed_cuts as D, tt1380_motor_history as M, tt1460_swept_face as S
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt1453_motion_prior')
PLAN = ROOT/'protocol.json'
BANK = ROOT/'experience.npz'
P = D.P
K = 12


def side(x):
    return 1 if x[0]+x[3]*(-1.53-x[1])/x[4]<0. else -1


def fold(v,s,center):
    out = np.array(v,dtype=float)[...,:5].copy()
    out[...,0] *= s
    out[...,4] = center+s*(out[...,4]-center)
    return out


def key(tick,center):
    x = tick['x']
    s = side(x)
    eta = (-1.53-x[1])/x[4]
    q = fold(tick['q'],s,center)
    return np.r_[-s*(x[0]+eta*x[3])/.055,eta/.025,x[2]/.085,s*x[3]/1.4,
                 x[4]/.65,x[5]/.8,q/[.45,.3,.3,.55,.5]]


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    s = _read(D.ROOT/'summary.json')
    ids = {r['launch'] for r in s['rows']}
    held = {M.A.finger(D.read(Path(r['f']))['points'][r['point']]['shot']) for r in s['rows']}
    train = [r for r in _read(M.PLAN)['train'] if r['launch'] not in ids and r['fingerprint'] not in held]
    center = float(np.pi/2-np.arctan2(*M.R.Arm().coef[-2:,1][::-1]))
    data = []
    for row in train:
        d = _read(Path(row['source']))
        pt = d.get('points',[d.get('point')])[row['point']]
        assert M.A.finger(pt['shot'])==row['fingerprint']
        for w,c in zip(pt['windows'],pt['credit'],strict=True):
            t = w['ticks']
            x = t[0]['x']
            if not c['legal'] or x is None or x[4]>-2. or len(t)<21:
                continue
            path = fold([h['ref'] for h in t[1:21]],side(x),center)
            data.append((key(t[0],center),path,row['launch']))
    a,b,c = map(np.array,zip(*data))
    np.savez_compressed(BANK,x=a,path=b,ids=c)
    files = [Path(m.__file__) for m in (D,M,M.R,S,P,P.E)]
    files.extend([Path(__file__),BANK,M.PLAN,M.R.MODEL,D.PLAN,D.DATA,D.ROOT/'summary.json',S.ROOT/'summary.json'])
    files.extend(Path(r['source']) for r in train)
    files.extend(Path(r['f']) for r in s['rows'])
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        center=center,n=len(data),launches=sorted(set(c.tolist())),
        method='At onset retrieve the twelve nearest whole successful target histories '
        'from earlier public observations, with reflected pan and roll and fixed feature scales. '
        'Weight by inverse squared distance. Test the mean, nearest and 64 linear combinations '
        'of centered histories with fixed Sobol Gaussian weights. Each target tracked with '
        'ordinary reference stride limits. No images or actions from later controls. Practice '
        'in the same 31 TT1430 mixed wings as TT1460. Check archived awards and exit velocity. '
        'Report mean, nearest, best common coefficient vector on other launches, incumbent '
        'and diagnostic union. Exclude all matching launches and measured releases from prior.',
        gate='Seek a legal option on at least 25 of 31 including prior, and at least two net '
        'improvement vs incumbent for one direct readout to proceed. Report case coverage '
        'outside the two previous banks. No promotion from isolated evidence.'))
    print(len(data),len(set(c.tolist())),center,flush=True)


def targets(tick,center,bank):
    d2 = ((bank['x']-key(tick,center))**2).sum(axis=1)
    idx = np.argsort(d2,kind='stable')[:K]
    weights = 1./(.25+d2[idx])
    paths = bank['path'][idx]
    avg = np.average(paths,axis=0,weights=weights)
    z = ndtri(qmc.Sobol(K,scramble=True,seed=14531212).random_base2(6))
    variants = avg+np.einsum('ij,jkl->ikl',z,(paths-avg))*1.25/np.sqrt(K)
    all_paths = np.concatenate([avg[None],paths[:1],variants])
    return fold(all_paths,side(tick['x']),center),idx


def drive(tick,paths,limits):
    step,lo,hi = [a[:5] for a in limits]
    target = np.clip(paths,lo,hi)
    ref = np.broadcast_to(tick['ref'][:5],target[:,0].shape).copy()
    out = np.zeros((len(paths),32,5))
    for j in range(20):
        out[:,j] = np.clip((target[:,j]-ref)/step,-.8,.8)
        ref += out[:,j]*step
    return out


def stats(rows):
    y = np.array([r['legal'] for r in rows])
    ids = np.array([r['launch'] for r in rows])
    chosen = [int(y[ids!=i].sum(axis=0).argmax()) for i in ids]
    v = np.c_[y[:,:3],y[np.arange(len(y)),chosen]]
    counts = v.sum(0)
    u = int(y.any(1).sum())
    return dict(legal=counts.tolist(),saved=(v&~v[:,:1]).sum(0).tolist(),
          lost=(~v&v[:,:1]).sum(0).tolist(),chosen=chosen,union=u,
          passed=bool(u>=25 and max(counts)>=counts[0]+2))


def run(slot):
    cfg = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in cfg['pins'].items())
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m = P.T.motor('prior')
    sim = P.cache._env(a).engine.predict
    rows = []
    start = process_time()
    with np.load(BANK) as f:
        bank = dict(f)
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in D.load(m):
            if r['family']=='other':
                continue
            t = w['ticks'][0]
            paths,idx = targets(t,cfg['center'],bank)
            u = drive(t,paths,m.limits)
            z = D.score(a,sim,c,latch,np.concatenate([D.tape(pt,w['t'])[None],u]))
            assert z['legal'][0]==r['paid']
            if r['touched']:
                np.testing.assert_allclose(z['exit'][0,2:5],r['checks'][1]['exit'],atol=1.e-7,rtol=0.)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],family=r['family'],
                  legal=z['legal'].tolist(),neighbors=idx.tolist(),hit=(z['approach'][:,18]>0).tolist()))
    out = stats(rows)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows,stats=out,cpu=process_time()-start))
    print(out)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
