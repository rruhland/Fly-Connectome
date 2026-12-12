"""Learn signed benefit of a five-tick approach pulse after seeing the bounce."""
from pathlib import Path
from multiprocessing import get_context
import sys
import numpy as np

from . import tt727_mixture_openings as P, tt713_early_offset as R
from .tt4_transfer_trial import _read,_write,_hash

T = P.T
ROOT = Path('artifacts/tt728_bounce_reflex')
PLAN = ROOT/'protocol.json'
MODEL = ROOT/'fit.json'
ROLES = ('drive','bounce','cue','constant','shuffle')


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    P.L.check()
    files = [Path(__file__),Path(P.__file__),Path(R.__file__),Path(T.__file__),P.PLAN,
             T.ROOT/'summary.json',T.PLAN,P.L.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Independent Astra proposal. Use 96 prior TT724 practice openings. Compare '
        'opposite five-tick joint changes numbered 3 vs 11 and 4 vs 12. Regress the paired '
        'benefit in legal awards with a small bounded margin bonus on projected crossing time, '
        'width and height, sideways speed and joint lag. Recursive least squares. Start at +5, '
        'waiting to +6 if the latest estimate is still descending. End before +10. Keep frozen '
        'on the separate TT727 approach histories. Same timing with only cue features, best '
        'constant full pulse from the four, and shuffled practice benefits. TT670 rehearsal only. '
        'The timing and activity were motivated by TT719 and TT712 cue and +5 observations.',
        gate='Require >=4 net modeled legal gains vs ordinary on 48 TT727 initial receipts, '
        '<=2 losses, and more legal than cue, constant and shuffled. Only then test native. '
        'Require unchanged rehearsal labels to agree with >=43/48 physical drive outcomes.'))


def check():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())


def when(h):
    x = h[19]['x']
    return 5 if x and x[5]>0 else 6


def crossing(x):
    t = (-1.53-x[1])/x[4]
    return np.array([60*t,x[0]+t*x[3],x[2]+t*x[5]-4.905*t*t,x[3]])


def features(h,age):
    a = h[14+age]
    x = next(r['x'] for r in h[14+age:13:-1] if r['x'] and r['x'][4]<-.85)
    f = crossing(x)
    return np.r_[f,abs(f[1]),abs(x[3]),np.subtract(a['ref'],a['q'])[:5]]


def fit(x,y):
    m,sd = x.mean(0),np.maximum(1.e-5,x.std(0))
    a = np.c_[np.ones(len(x)),np.tanh((x-m)/sd)]
    model = R.Learner(a[:0],y[:0])
    model.run(a,y)
    return dict(mean=m.tolist(),scale=sd.tolist(),w=model.w.tolist())


def train():
    check()
    tables = P.L.check()
    src = [r for k in T.PANELS for r in tables[k]]
    rows = [r for k in T.PANELS for r in T.material(k)]
    assert [r['arrival'] for r in rows]==[v['arrival'] for v in src]
    y = np.array([r['grades'] for r in src])
    loss,ok,place = y.transpose(2,0,1)
    benefit = ok+.05*np.clip(place,0,1.2)-.01*np.clip(loss,0,15)
    goal = benefit[:,3:5]-benefit[:,11:13]
    ids = np.array([3,4,11,12])
    j = int(ids[np.argmax(ok[:,ids].sum(0))])
    h = [r['h'] for r in rows]
    cue = np.stack([features(v,0) for v in h])
    x = np.stack([features(v,when(v)) for v in h])
    labels = np.array([crossing(v[24]['x'])[2] for v in h])
    gaps = [float(np.median(abs(z[:,2]-labels))) for z in (cue,x)]
    print(j,gaps)
    _write(MODEL,dict(protocol=_hash(PLAN),bounce=fit(x,goal),cue=fit(cue,goal),constant=j,
                      shuffle=fit(x,np.random.default_rng(728).permutation(goal)),height_gap=gaps))


def shift(h,fit,role):
    move = np.zeros((10,5))
    if role=='drive':
        return move
    t = when(h)
    if role=='constant':
        return T.U.probes()[fit['constant']-1].copy()*np.greater_equal(np.arange(10),t)[:,None]
    p = fit[role]
    x = features(h,0 if role=='cue' else t)
    z = np.r_[1.,np.tanh((x-p['mean'])/p['scale'])]
    w = np.tanh((z@p['w'])/.2)
    w /= max(1.,np.abs(w).sum())
    move[t:] = w@T.U.probes()[2:4,5,:]
    return move


def trial(pair):
    r,fit = pair
    h = r['history']
    actions = [shift(h[:21],fit,k) for k in ROLES]
    return T.evaluate(h,np.array(r['approach']),actions,T.U.actor)


def run():
    check()
    fit = _read(MODEL)
    assert fit['protocol']==_hash(PLAN)
    src = P.ROOT/'summary.json'
    files = [P.path(i) for i in P.COHORT]
    assert [_hash(f) for f in files]==_read(src)['files']
    rows = [_read(f)['results'][0] for f in files]
    T.E.F.compiled()
    with get_context('fork').Pool(4,initializer=T.U.init) as pool:
        grades = pool.map(trial,[(r,fit) for r in rows])
    results = P.L.stats(np.array(grades))
    n = results['legal']
    results['correct'] = sum(r['legal']==bool(g[0][1]) for r,g in zip(rows,grades,strict=True))
    results['advance'] = n[1]>=n[0]+4 and results['losses'][1]<=2 and n[1]>max(n[2:]) and results['correct']>=43
    print(results)
    _write(ROOT/'summary.json',dict(roles=ROLES,model=_hash(MODEL),source=_hash(src),results=results,grades=grades))


if __name__=='__main__':
    {'design':design,'train':train,'run':run}[sys.argv[1]]()
