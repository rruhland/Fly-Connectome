"""Fit a common robust feedback movement to two early right failures."""
from copy import copy
from types import SimpleNamespace
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt978_practice_order as R
from .tt4_transfer_trial import _read,_write,_hash

T,A,S,U = R.T,R.A,R.S,R.U
ROOT = Path('artifacts/tt979_common_stroke')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(R.PLAN)
    jobs = []
    files = [Path(__file__),R.PLAN,R.ROOT/'summary.json',Path(T.C.__file__),Path(T.Q.__file__)]
    for i,b in enumerate(p['jobs']):
        for c in b['cases']:
            if c['key'][1]*1.6<=17:
                jobs.append(dict(job=b['job'],c=c,i=i,train=i in (7,13)))
    assert sum(x['train'] for x in jobs)==2 and len(jobs)==9
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(jobs=sorted(jobs,key=lambda b:not b['train']),seed=979121226,
        method='Exploratory. Five of six faults that defeated all TT978 '
        'interventions projected <=17 frames. Take the first two failures '
        'in that group and train one shared drive of 32 frames. Search '
        'smooth coordinated changes from both earlier drives, with joint '
        'feedback, prioritizing the worse training departure, then screen '
        'the best legal shared drives for noise tolerance. Use TT951 '
        'training teacher only. No access to simulator at deployment. '
        'Evaluate once on the remaining three failures and four wins '
        'including every approach matching the timing rule. Transfer of '
        'one drive, no use of the original tape after the cue. Compare '
        'with the unchanged two starting movements. Historical only.',
        gate='For a viable shared skill need both training awards and '
        'at least two of the three further failures with at most one '
        'of four controls spoiled. If holding wins fails report any '
        'rescue, do not tune a rule for these nine.')
    _write(PLAN,p)


def scene(a,m,b):
    pt = A.episode(b['job'])
    c = b['c']
    n,x = T.V.cue(pt['windows'][c['k']])
    assert n==c['lead'] and x.tolist()==c['key']
    a.launch(pt['shot'],card=pt['card'])
    a.partner.reset(seed=pt['card']['seed'])
    sim = A.L.F.native.Rollout(a,1)
    for u in pt['actions'][:pt['windows'][c['k']]['t']-n]:
        end,cap,_ = T.O.advance(a,np.array(u))
        assert not end and not cap
    d,args = T.Q.block(m,pt,c['k'],n)
    assert np.array_equal(a.joints,args[1])
    names = ['_joint_increments','_joint_low','_joint_high','_received_bounce',
             'rate_scale','velocity_guard','robust_contact','clearance_margin','motor_envelope']
    sim.arena = SimpleNamespace(data=copy(a.data),**{name:getattr(a,name) for name in names})
    env = SimpleNamespace(engine=SimpleNamespace(predict=sim))
    def assess(drives):
        return T.C.teacher(env,drives,args)[:2]
    assert assess(d[None])[0][0]==c['paid']
    return d,assess


def fit(sources,seed):
    rng = np.random.default_rng(seed)
    basis = np.zeros((32,3))
    basis[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    anchors = np.array([d for d,_ in sources])
    def measure(drives):
        y,cost = [np.array(v) for v in zip(*(f(drives) for _,f in sources))]
        return y,cost
    history,stable = [],[]
    # Preserve diversity across starting postures.
    for origin,d in enumerate(anchors):
        center = np.zeros(15)
        cov = .2**2*np.eye(15)
        elite = center[None]
        for _ in range(4):
            noise = rng.normal(size=(12,15))@np.linalg.cholesky(cov).T
            z = np.vstack((elite,center+noise,center-noise))
            drives = d+basis@z.reshape(-1,3,5)
            y,cost = measure(drives)
            score = 50*(~y).sum(0)+cost.max(0)+.2*cost.mean(0)+.03*(z*z).sum(1)
            order = np.argsort(score)
            history.append(dict(origin=origin,z=z.tolist(),legal=y.tolist(),cost=cost.tolist()))
            elite = z[order[:6]]
            center = elite.mean(0)
            cov = .4*cov+.6*np.cov(elite.T)+.025**2*np.eye(15)
            stable.extend((float(score[i]),origin,z[i].tolist()) for i in range(len(z)) if y[:,i].all())
    pool = []
    for _,origin,z in sorted(stable):
        drive = anchors[origin]+basis@np.reshape(z,(3,5))
        if all(np.linalg.norm(drive-u)>.05 for u in pool):
            pool.append(drive)
        if len(pool)==8:
            break
    if not pool:
        return dict(history=history)
    noise = basis@(rng.normal(size=(8,3,5))*.02)
    good = measure((np.array(pool)[:,None]+noise).reshape(-1,32,5))[0].reshape(2,len(pool),8)
    strength = good.sum(2)
    pick = int(np.argmax(20*strength.min(0)+strength.sum(0)))
    return dict(history=history,drive=pool[pick].tolist(),pick=pick,screen=good.tolist())


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    T.C.compiled()
    S.C.worker([2])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    start = process_time()
    def make(b):
        with U.Y.course(a),S.C.NEAR.local.partner.enabled([]):
            return scene(a,m,b)
    train = [make(b) for b in p['jobs'] if b['train']]
    z = fit(train,p['seed'])
    _write(ROOT/'fit.json.gz',dict(protocol=_hash(PLAN),**z))
    rows = []
    if 'drive' in z:
        ds = np.stack([z['drive'],train[0][0],train[1][0]])
        for j,b in enumerate(p['jobs']):
            _,f = train[j] if b['train'] else make(b)
            rows.append(dict(i=b['i'],old=b['c']['paid'],paid=f(ds)[0].tolist()))
            print(rows[-1],flush=True)
    saved = sum(r['paid'][0] and not r['old'] for r in rows[2:])
    lost = sum(r['old'] and not r['paid'][0] for r in rows[2:])
    ok = saved>=2 and lost<=1 and all(r['paid'][0] for r in rows[:2])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),fit=_hash(ROOT/'fit.json.gz'),
        rows=rows,saved=saved,lost=lost,advance=ok,cpu=process_time()-start))
    print(saved,lost,ok,round(process_time()-start,1))


if __name__=='__main__':
    globals()[sys.argv[1]]()
