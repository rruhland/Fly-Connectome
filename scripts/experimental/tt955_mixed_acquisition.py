"""Measure reuse of a search distribution on every mixed TT934 failure."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import tt954_early_transfer as V,tt934_early_games as Y
from .tt4_transfer_trial import _read,_write,_hash

Q,A,S,C = V.Q,V.A,V.S,V.C
ROOT = Path('artifacts/tt955_mixed_acquisition')
PLAN = ROOT/'protocol.json'


def prior(rows):
    # Each approach with a success contributes one normalized second moment.
    # Sign symmetry preserves exploration of the opposite adjustment.
    groups = []
    for r in rows:
        z = r.get('lesson')
        if not z or not z['legal']:
            continue
        good = np.unique([v for h in z['history'] for v,y in zip(
            h['coeff'],h['legal'],strict=True) if y],axis=0)
        unit = good/np.linalg.norm(good,axis=1)[:,None]
        groups.append(unit.T@unit/len(unit))
    assert len(groups)==8
    return .20**2*(.5*np.eye(15)+7.5*np.mean(groups,axis=0))


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(C.PLAN)
    p['pins'].update(_read(Y.PLAN)['pins'])
    files = [Path(__file__),C.PLAN,C.ROOT/'summary.json',Path(C.__file__),Path(Q.__file__),
             Y.PLAN,Y.ROOT/'early.json',V.PLAN,V.ROOT/'summary.json']
    rows = []
    seen = set()
    for i,b in enumerate(p['jobs']):
        f = C.path(i)
        assert _hash(f)==_read(C.ROOT/'summary.json')['files'][i]
        files.append(f)
        rows.extend(_read(f)['rows'])
        seen.add(A.episode(b['job'])['card']['id'])
    jobs = []
    for i,h in zip(Y.INDICES,_read(Y.ROOT/'early.json')['files'],strict=True):
        f = Y.ROOT/f'early-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        points = _read(f)['points']
        pt = points[-1]
        assert pt['card']['id'] not in seen
        assert not pt['credit'][-1]['legal'] and pt['credit'][-2]['legal']
        jobs.append(dict(job=dict(tag='combined',i=i,f=str(f),j=len(points)-1),
                         cases=[dict(k=len(pt['credit'])-j,paid=j==2) for j in (2,1)]))
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,jobs=jobs,seed=955121226,cov=prior(rows).tolist(),
        method='For all twelve TT934 early losses and the last win '
        'in the same point, verify the reference from visual onset '
        'under TT951. On each loss give the TT951 teacher 96 new '
        'perturbations in four rounds. Compare isotropic search to '
        'symmetric covariance from prior TT951 successful changes on '
        'disjoint launches. Match trace, draws and adaptation. Choose '
        'a robust demonstration with TT952 screening. Measure the '
        'first legal proposal and independent held perturbations. '
        'No teacher scores or simulator state in the player. '
        'This tests acquisition during training only.',
        gate='Require >=23/24 original agreements, all failures correct. '
        'For a new skill set need >=8 cases legal on >=9/12 probes '
        'in either method. For faster acquisition require >=2 additional '
        'solved within 24 proposals and lower total first-success '
        'cost at fixed cap with no fewer robust examples. No tuning.'))


def search(env,d,args,seed,cov):
    rng = np.random.default_rng(seed)
    basis = np.zeros((32,3))
    basis[:20] = np.cos(np.outer((np.arange(20)+.5)*np.pi/20,np.arange(3)))
    center,elite = np.zeros(15),np.zeros((1,15))
    history = []
    for _ in range(4):
        noise = rng.normal(size=(12,15))@np.linalg.cholesky(cov).T
        z = np.vstack((elite,center+noise,center-noise))
        y,cost,_ = C.teacher(env,d+basis@z.reshape(-1,3,5),args)
        order = np.argsort(cost+.03*(z*z).sum(1))
        history.append(dict(coeff=z.tolist(),legal=y.tolist(),cost=cost.tolist()))
        elite = z[order[:6]]
        center = elite.mean(0)
        cov = .4*cov+.6*np.cov(elite.T)+.025**2*np.eye(15)
    paid = sum((r['legal'][-24:] for r in history),[])
    first = paid.index(True)+1 if any(paid) else 97
    result = dict(first=first,history=history,score=0)
    if first==97:
        return result
    sample = Q.diversity(dict(legal=True,history=history))
    drives = d+basis@sample.reshape(-1,3,5)
    def assess(x,n):
        noise = basis@(rng.normal(size=(n,3,5))*.02)
        y = C.teacher(env,(x[:,None]+noise).reshape(-1,32,5),args)[0]
        return y.reshape(len(x),n).astype(int)
    train = assess(drives,6)
    idx = int(np.argmax(train.sum(1)))
    final = drives[idx]
    check = assess(final[None],12)[0]
    result.update(drive=final.tolist(),index=idx,train=train.tolist(),test=check.tolist(),score=int(sum(check)))
    return result


def path(i):
    return ROOT/f'point-{i:02}.json.gz'


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    C.compiled()
    S.C.worker([slot])
    a = S.M.WORLD[0][0]
    a.max_steps = 1000000
    m = A.G.motor('combined')
    for i,b in enumerate(p['jobs']):
        if i%3!=slot:
            continue
        f = path(i)
        def trial(a,env,m,pt,c):
            d,args = Q.block(m,pt,c['k'],0)
            assert np.array_equal(a.joints,args[1])
            y = bool(C.teacher(env,d[None],args)[0][0])
            z = dict(c=c,observed=y)
            if not y and not c['paid']:
                for role,cov in [('cold',np.eye(15)*.20**2),('prior',np.array(p['cov']))]:
                    z[role] = search(env,d,args,p['seed']+i,cov)
            return z
        if not f.exists():
            t = process_time()
            result = C.T.replay(a,b,m,trial)
            _write(f,dict(protocol=_hash(PLAN),rows=result,cpu=process_time()-t))
        z = _read(f)
        assert z['protocol']==_hash(PLAN)
        v = z['rows'][-1]
        print(i,[r['observed'] for r in z['rows']],[(v[k]['first'],v[k]['score'])
              for k in ('cold','prior') if k in v],flush=True)


def report():
    rows,files,cpu = [],[],0.
    for i,b in enumerate(_read(PLAN)['jobs']):
        f = path(i)
        z = _read(f)
        assert z['protocol']==_hash(PLAN) and [r['c'] for r in z['rows']]==b['cases']
        files.append(_hash(f))
        cpu += z['cpu']
        rows.extend(z['rows'])
    agree = sum(r['observed']==r['c']['paid'] for r in rows)
    missed = [r for r in rows if 'cold' in r]
    ok = len(missed)==12 and agree>=23
    stats = {}
    for k in ('cold','prior'):
        first = [r[k]['first'] for r in missed]
        stats[k] = dict(total=sum(first),early=sum(x<=24 for x in first),paid=sum(x<97 for x in first),
                       robust=sum(r[k]['score']>=9 for r in missed))
    a,b = stats.values()
    accel = ok and b['early']>=a['early']+2 and b['total']<a['total'] and b['robust']>=a['robust']
    robust = sum(max(r[k]['score'] for k in stats)>=9 for r in missed)
    print(agree,stats,accel,robust,ok,cpu)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),files=files,cpu=cpu,agreement=agree,
        stats=stats,acceleration=accel,robust=robust,advance=ok and robust>=8))


if __name__=='__main__':
    if sys.argv[1]=='run':
        run(int(sys.argv[2]))
    else:
        globals()[sys.argv[1]]()
