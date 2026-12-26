"""CL1279. Evaluate shared lift across neighboring impact dynamics. Offline only."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import energy_paths as old
from .energy_paths import sim

ROOT = Path('artifacts/cl1279_tolerant_motion')
SOURCE = old.ROOT/'results.json'


def conditions(r):
    p = np.array(r['params'])
    gains = np.array(json.loads(sim.FIT.read_text())['fits']['original'])
    nominal = gains[[1,0,2] if r['group']%2 else [0,1,2]].ravel()
    for elbow,e,angle in (list(product((1.,0.),(.675,.665,.685),(0.,)))+
                          list(product((.5,),(.67,.68),(-.25,.25)))):
        q = p.copy()
        q[31:58] = elbow*p[31:58]+(1-elbow)*nominal
        q[109] = e
        if angle:
            shift = np.deg2rad(angle)
            q[108] += shift
            x,y,z = p[121:124]
            h = np.hypot(x,z)
            q[121:124] = np.cos(shift)*np.array([x,y,z])+np.sin(shift)*np.array([-x*y/h,h,-z*y/h])
            flex = sum(m[2]*m[3] for m in p[128:].reshape(2,5))
            q[124:127] += flex*(q[121:124]-p[121:124])
        yield q


def grade(test,params,u,origin):
    outcomes = [test(p,u) for p in params]
    score = [old.score(x,u,origin) for x in outcomes]
    f,n,rough = map(np.asarray,zip(*score,strict=True))
    return .5*(f.mean(axis=0)+f.min(axis=0)),n,outcomes[0]


def search(r,prior,test,params,lock):
    rng = np.random.default_rng(127900+r['seed'])
    original = np.array(r['commands'][0])
    stop = r['length']
    origin = np.array(r['params'][110:115],int)
    cut = int(np.ceil(30*r['checks'][0][lock-1][3]-r['params'][107]-1.e-8))
    assert cut<stop
    seed = np.array([original,prior['locked']['commands']])[:,:,1:4]
    pool = np.diff(seed,axis=1,prepend=np.broadcast_to(origin[1:4],(2,1,3)))
    progress = []
    for _ in range(old.EPOCHS):
        inputs = pool[rng.integers(len(pool),size=old.BATCH)].astype(float)
        inputs[:len(pool)] = pool
        n = old.BATCH-len(pool)
        start = rng.integers(cut,stop,(n,1,1))
        end = start+rng.integers(2,15,(n,1,1))
        t = np.arange(len(original))[None,:,None]
        mask = (start<=t)&(t<end)
        mask[:n//4] = True
        noise = rng.normal(size=(n,len(original),4))
        noise[:,1:-1] = (noise[:,:-2]+2*noise[:,1:-1]+noise[:,2:])*.4
        inputs[len(pool):] += (noise[:,:,:3]+noise[:,:,3:])*mask*rng.choice([1,2,4,6],(n,1,1))
        u = np.broadcast_to(original,(old.BATCH,*original.shape)).copy()
        u[:,:,1:4] = old.smooth(original[:,1:4],origin[1:4],cut,stop,inputs)
        f,runs,hits = grade(test,params[:6],u,origin)
        ranking = np.argsort(-f,kind='stable')
        best = ranking[0]
        progress.append(runs[:,best].tolist())
        distinct = np.unique(f[ranking],return_index=True)[1]
        elite = ranking[np.sort(distinct)[:16]]
        pool = np.diff(u[elite,:,1:4],axis=1,prepend=np.broadcast_to(origin[1:4],(len(elite),1,3)))
    a = u[best]
    assert np.array_equal(a[:cut],original[:cut]) and np.array_equal(a[stop:],original[stop:])
    assert np.array_equal(a[:,::4],original[:,::4])
    accel = np.diff(a[:,1:4],n=2,axis=0,prepend=np.tile(origin[1:4],(2,1)))
    assert np.max(abs(accel[cut:]))<=8
    return dict(commands=a.tolist(),cut=cut,progress=progress)


def probe(g):
    start = process_time()
    records = json.loads(old.SOURCE.read_text())['rows']
    prior = {r['seed']:r for r in json.loads(SOURCE.read_text())['rows']}
    rows = []
    with sim.runtime() as test:
        for r in records:
            if r['panel']!='online' or r['group']!=g or r['seed'] not in prior:
                continue
            b = prior[r['seed']]
            params = list(conditions(r))
            s = dict(seed=r['seed'],g=g)
            models = dict(ordinary=dict(commands=r['commands'][0]),single=dict(commands=b['locked']['commands']),
                          first=search(r,b,test,params,1))
            if b['actual']['changes']['same']>=2:
                models['second'] = search(r,b,test,params,2)
            for k,m in models.items():
                u = np.array([m['commands']])
                _,runs,hits = grade(test,params,u,params[0][110:115])
                m.update(train=runs[:6,0].tolist(),shift=runs[6:,0].tolist(),hits=hits[0,hits[0,:,3]>0].tolist())
                if 'progress' in m:
                    assert m['train']==m['progress'][-1]
                s[k] = m
            rows.append(s)
            print(r['seed'],s['first']['train'],s['first']['shift'],flush=True)
    # Replay both changed histories in the original full-session simulator.
    lookup = {r['seed']:r for r in rows}
    def options(r,cut):
        if r['seed'] not in lookup:
            return []
        s = lookup[r['seed']]
        return [(np.array(s[k]['commands'])*sim.STEP).tolist() for k in ('first','second') if k in s]
    cpu = process_time()-start
    with patch.object(sim,'perturb',options):
        verified,elapsed = sim.capture(('online',g))
    for record in verified:
        if record['seed'] not in lookup:
            continue
        r = lookup[record['seed']]
        for k,ref in zip([k for k in ('first','second') if k in r],record['checks'][1:],strict=True):
            np.testing.assert_allclose(r[k]['hits'],ref,atol=1.e-7,rtol=0.)
    return rows,cpu+elapsed


def summary(rows):
    result = {}
    for k in ('ordinary','single','first','second'):
        def report(rs):
            def counts(key,keep):
                lengths = [keep(r[k][key]) for r in rs]
                return [sum(n>=i for n in lengths) for i in (1,2,3,4)]
            return dict(n=len(rs),central=counts('train',lambda v:v[0]),train=counts('train',min),
                        shifted=counts('shift',min),any_shift=counts('shift',max))
        result[k] = dict(pairs=report([r for r in rows if 'second' in r]))
        if k!='second':
            result[k]['all'] = report(rows)
    return result


def main():
    with ProcessPoolExecutor(4) as pool:
        data,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(data,[])
    files = {Path(__file__),SOURCE,ROOT/'PROTOCOL.md',*map(Path,json.loads(SOURCE.read_text())['pins'])}
    result = dict(rows=rows,stats=summary(rows),cpu=sum(cpu),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['stats'],result['cpu'])


if __name__=='__main__':
    main()
