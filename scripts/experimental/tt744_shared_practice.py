"""Compare authority of two shared changes to the whole rolling movement policy."""
from pathlib import Path
from itertools import product
from time import process_time
from multiprocessing import get_context
import sys
import numpy as np
from scipy.linalg import hadamard
from . import tt743_tolerated_movement as R
from .tt4_transfer_trial import _read,_write,_hash

T,U = R.T,R.U
ROOT = Path('artifacts/tt744_shared_practice')
PLAN = ROOT/'protocol.json'
SIGN = hadamard(8)[:,1:6]
ALL = np.array(list(product([-1,1],repeat=5)))


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    T.check()
    R.check()
    files = [Path(__file__),Path(T.__file__),Path(R.__file__),T.ROOT/'summary.json',T.BANK,T.PLAN,R.PLAN]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='Known TT742 practice, no fresh data. Revision reflex from exploratory analysis. '
        'At +5 take the newly decoded first five drives minus the five already used. Add their '
        'mean times a fixed signed joint gain for ticks +5 through +9. Test eight balanced '
        'Hadamard patterns on the top 70 Frobenius gaps. Complete all 32 signs on their '
        '13 baseline misses to measure sensitivity to any one sign flip. '
        'Independently test resampling whole demonstrations, multiplying their weight by '
        'exp(+-1.5) at all eleven readings using eight complementary random partitions '
        'of the 960 examples. Test all 19 misses and all openings. Grade via TT743 full '
        'feedback rehearsal, check baseline replay, report control losses and hindsight ceilings.',
        gate='Reflex needs >=9 of 13 misses available under the eight patterns, with a legal '
        'one-sign neighbor for >=half the repaired cases. Resampling needs >=12 of 19 misses '
        'available with >=8 having at least two rescues. Passing justifies testing learning only.'))


def check():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def reflex(d,g,sign):
    out = np.tile(d,(len(sign),1,1))
    out[:,5:10] += (sign*g.mean(0))[:,None,:]
    return out


def resample(policy,h,weights):
    out = np.empty((len(weights),20,5))
    for j,b in enumerate(policy.policy):
        k = T.L.key(h[14+j]['x'])
        dist,ids = b.tree.query(k,k=80)
        z = np.column_stack([np.ones(len(ids)),b.x[ids]-k])
        w = weights[:,ids]/np.maximum(dist,.12)**2
        wz = z.T[None]*(w/w.sum(1,keepdims=True))[:,None,:]
        reg = np.diag(np.r_[0.,np.full(len(k),.025)])
        code = np.linalg.solve(wz@z+reg,wz@b.y[ids,:40])[:,0]
        end = 20 if j==10 else j+1
        out[:,j:end] = T.Q.decode(code)[:,j:end]
    return out


def patterns():
    s = np.random.default_rng(744).choice([-1.,1.],(8,960))
    return np.exp(1.5*np.vstack([np.zeros(960),s,-s]))


def run():
    check()
    start = process_time()
    rows = list(T.cases('practice'))
    src = _read(T.ROOT/'summary.json')
    assert [r[-2]['arrival'] for r in rows]==src['arrivals']
    ref = np.array(src['grades'])[:,3]
    ok = ref[:,1].astype(bool)
    first = np.array([r[-1] for r in rows])
    p = T.Policy()
    gaps = np.stack([p.read(5,h[19]['x'])[0][:5]-d[2,:5] for h,_,d,*_ in rows])
    norms = np.linalg.norm(gaps,axis=(1,2))
    high = np.argsort(-norms)[:70]
    assert sum(~ok[high])==13
    donors = np.where(first|~ok)[0]
    signs = np.vstack([np.zeros(5),SIGN,[a for a in ALL if not (a==SIGN).all(1).any()]])
    items = []
    for i in high:
        h,_,d,*_ = rows[i]
        items.append((h,reflex(d[2],gaps[i],signs[:9] if ok[i] else signs)))
    for i in donors:
        h,_,d,*_ = rows[i]
        v = resample(p,h,patterns())
        np.testing.assert_allclose(v[0],d[2],atol=1.e-11,rtol=0.)
        items.append((h,v))
    prep = process_time()-start
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        y,cpu = zip(*pool.map(R.trial,items,chunksize=1))
    np.testing.assert_allclose(np.stack([v[0] for v in y]),ref[np.r_[high,donors]],atol=1.e-9,rtol=0.)
    a = np.stack([v[:9] for v in y[:70]])[:,:,1].astype(bool)
    b = np.stack(y[70:])[:,:,1].astype(bool)
    repaired = ~a[:,0]&a[:,1:].any(1)
    stable = []
    for i in np.flatnonzero(repaired):
        good = signs[y[i][:,1].astype(bool)]
        hits = signs[:9][a[i]]
        stable.append(bool(((hits[:,None]!=good).sum(-1)==1).any()))
    count = b[~b[:,0]].sum(1)
    stats = dict(reflex=R.stats(a),resample=R.stats(b),gap=float(norms[high[-1]]),
                 repaired=int(sum(repaired)),neighbor=sum(stable),available=int(sum(count>0)),
                 multiple=int(sum(count>=2)),reflex_pass=bool(sum(repaired)>=9 and 2*sum(stable)>=sum(repaired)),
                 donor_pass=bool(sum(count>0)>=12 and sum(count>=2)>=8),cpu=sum(cpu),prep=prep)
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,high=high.tolist(),
        donors=donors.tolist(),signs=signs.tolist(),grades=[v.tolist() for v in y]))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
