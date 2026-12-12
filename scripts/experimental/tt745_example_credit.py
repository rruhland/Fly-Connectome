"""Assign credit to individual demonstrations after a rolling movement fails."""
from pathlib import Path
from multiprocessing import get_context
from time import process_time
import sys
import numpy as np
from . import tt744_shared_practice as A
from .tt4_transfer_trial import _read,_write,_hash

T,R,U = A.T,A.R,A.U
ROOT = Path('artifacts/tt745_example_credit')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists():
        raise FileExistsError(PLAN)
    A.check()
    src = A.ROOT/'summary.json'
    assert _read(src)['stats']['donor_pass']
    files = [Path(__file__),Path(A.__file__),A.PLAN,src,T.ROOT/'summary.json',T.BANK]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='One chronological TT742 practice pass. Predict once before each award with '
        'one weight per TT476 demonstration shared by all eleven sightings. Each success '
        'accumulates the squared product of local affine leverage and drive residual by '
        'example over the issued rows. On failure probe deleting or increasing to 12 the '
        'weight of one of the 12 most influential yet unedited examples. Same nominal '
        'receipt and full movement. If any paid, keep the legal edit with the least '
        'squared weight change times cumulative paid sensitivity plus current sensitivity. '
        'Also store a comparison ledger choosing the lowest nominal cost of the same paid '
        'options on the same lesson stream. Regrade full practice with both ledgers. '
        'Single forward read in play. This learning experiment uses a nominal training court.',
        gate='Advance protected weights to historical TT710 transfer if endpoint >=335/349 '
        'with <=4 losses vs TT742, no net opening loss and >=328 during acquisition. Report '
        'protection comparison separately. Stop if practice gate fails.'))


def check():
    A.check()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())


def exposure(policy,h,w):
    total = np.zeros(len(w))
    for j,b in enumerate(policy.policy):
        k = T.L.key(h[14+j]['x'])
        dist,ids = b.tree.query(k,k=80)
        z = np.column_stack([np.ones(len(ids)),b.x[ids]-k])
        mass = w[ids]/np.maximum(dist,.12)**2
        wz = z.T*(mass/mass.sum())
        reg = np.diag(np.r_[0.,np.full(len(k),.025)])
        coef = np.linalg.solve(wz@z+reg,wz)
        residual = b.y[ids,:40]-z@(coef@b.y[ids,:40])
        end = 20 if j==10 else j+1
        effect = T.Q.decode(coef[0,:,None]*residual)[:,j:end]
        total[ids] += np.sum(effect**2,axis=(1,2))
    return total


def changes(w,e):
    ids = np.argsort(-np.where(w==1.,e,-1.))[:12]
    assert np.all(w[ids]==1.)
    out = np.tile(w,(24,1))
    ix = np.tile(ids,2)
    out[np.arange(24),ix] = np.repeat([0.,12.],12)
    return ix,out


def select(ix,changes,y,risk):
    paid = np.flatnonzero(y[:,1])
    if not len(paid):
        return None,None
    impact = risk[ix]*(changes[np.arange(len(ix)),ix]-1.)**2
    return int(paid[np.argmin(impact[paid])]),int(paid[np.argmin(y[paid,0])])


def course(policy,rows,pool):
    w = np.ones(960)
    cost = w.copy()
    protected = np.zeros_like(w)
    before,lessons = [],[]
    cpu = 0.
    for i,(h,_,d,*_) in enumerate(rows):
        drive = A.resample(policy,h,w[None])
        if not lessons:
            np.testing.assert_allclose(drive[0],d[2],rtol=0.,atol=1.e-11)
        (score,),sec = pool.apply(R.trial,((h,drive),))
        cpu += sec
        before.append(score)
        e = exposure(policy,h,w)
        if score[1]:
            protected += e
            continue
        ix,options = changes(w,e)
        alt = A.resample(policy,h,options)
        y,seconds = zip(*pool.map(R.trial,[(h,v) for v in np.split(alt,8)],chunksize=1))
        cpu += sum(seconds)
        y = np.vstack(y)
        a,b = select(ix,options,y,protected+e)
        lessons.append(dict(i=i,ids=ix[:12].tolist(),scores=y.tolist(),choice=a,cheapest=b))
        if a is not None:
            w = options[a].copy()
            cost[ix[b]] = options[b,ix[b]]
            protected += exposure(policy,h,w)
    return np.stack(before),lessons,np.stack([w,cost]),cpu


def assess(policy,rows,weights,pool):
    tasks = [(r[0],A.resample(policy,r[0],weights)) for r in rows]
    y,cpu = zip(*pool.map(R.trial,tasks,chunksize=2))
    return np.stack(y),sum(cpu)


def run():
    check()
    start = process_time()
    p = T.Policy()
    rows = list(T.cases('practice'))
    src = _read(T.ROOT/'summary.json')
    assert [r[-2]['arrival'] for r in rows]==src['arrivals']
    ref = np.array(src['grades'])[:,3]
    first = np.array([r[-1] for r in rows])
    U.E.F.compiled()
    with get_context('fork').Pool(4,initializer=U.init) as pool:
        stream,events,weights,train = course(p,rows,pool)
        after,test = assess(p,rows,weights,pool)
    n = events[0]['i']+1
    np.testing.assert_allclose(stream[:n],ref[:n],rtol=0.,atol=1.e-9)
    y = np.stack([ref,stream,after[:,0],after[:,1]],axis=1)
    ok = y[:,:,1].astype(bool)
    stats = R.stats(ok)
    stats.update(opening=R.stats(ok[first]),train=train,test=test,main=process_time()-start,
                 lessons=sum(r['choice'] is not None for r in events),
                 deleted=(weights==0.).sum(1).tolist(),boost=(weights>1.).sum(1).tolist())
    stats['advance'] = bool(ok[:,2].sum()>=335 and stats['lost'][2]<=4 and
                      ok[first,2].sum()>=ok[first,0].sum() and ok[:,1].sum()>=328)
    print(stats)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),stats=stats,grades=y.tolist(),
            events=events,weights=weights.tolist(),roles=['TT742','before','protected','cost']))


if __name__=='__main__':
    {'design':design,'run':run}[sys.argv[1]]()
