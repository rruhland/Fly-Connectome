"""CL1318. Offline test of early versus late transfer back to visual feedback."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import momentum as fit
from .pair_lift import viable

ROOT = Path('artifacts/cl1318_lift_reserve')
FORK = fit.slide.fork
MODES = ('original','revised','deadline','full')


def tape(r,w,end):
    origin = np.array(r['params'][111:114],int)
    t = np.array(r['commands'][0])
    pos,v = np.zeros(3),np.zeros(3)
    strength = np.clip((r['ratio']-.58)/.06,0,1)
    if not strength:
        return t
    lo,hi = np.maximum(-34,-34-origin),np.minimum(34,34-origin)
    for i in range(r['length']):
        h = r['h']-i
        goal = t[i,1:4]-origin
        if i<end:
            d = fit.changes(w[None],h,r['ratio'],np.array(r['response']),pos[None],v[None])[0]
            goal = goal+strength*(pos+d-goal)
        delta = np.clip(np.floor(goal+.5)-pos,np.maximum(-8,v-8),np.minimum(8,v+8))
        y = np.clip(pos+delta,lo,hi)
        v,pos = y-pos,y
        t[i,1:4] = origin+pos
    t[r['length']:,1:4] = origin+pos
    return t


def search(test,r,initial,lock):
    """Upper opportunity estimate. Allow pitch edits only after lock."""
    p = np.array(r['params'])
    origin = np.rint(p[110:115]).astype(int)
    rng = np.random.default_rng(131800+r['seed'])
    pool = np.diff(initial,axis=0,prepend=[origin])[None]
    best = 0
    for _ in range(12):
        x = pool[rng.integers(len(pool),size=64)].astype(float)
        noise = rng.normal(size=(64,len(initial),4))
        noise[:,1:-1] = .4*(noise[:,:-2]+2*noise[:,1:-1]+noise[:,2:])
        x[:,lock:,1:4] += rng.choice([1.,3.,6.],(64,1,1))*(noise[:,lock:,:3]+noise[:,lock:,3:])
        x[:len(pool)] = pool
        u = viable(initial,origin,r['length'],x)
        u[:,:,[0,4]] = initial[:,[0,4]][None]
        assert np.all(u[:,:lock]==initial[:lock])
        cost,done,_ = fit.evaluate(test,r,u)
        best = max(best,int(done.sum(axis=1).max()))
        if best==2:
            break
        keep = np.argsort(-cost,kind='stable')[:8]
        pool = np.diff(u[keep],axis=1,prepend=np.broadcast_to(origin,(8,1,5)))
    return best


def run(g):
    start = process_time()
    data = json.loads(fit.DATA.read_text())['rows']
    trained = json.loads(fit.WEIGHTS.read_text())['folds'][g//2]
    raw = fit.slide.run.play.sim.play.read(fit.slide.run.path(g))[:8]
    rows = []
    with FORK.runtime() as test:
        for r,record in zip(data[g*8:g*8+8],raw,strict=True):
            if 'params' not in r:
                continue
            assert r['seed']==record['seed'] and r['seed'] not in trained['training']
            v = record['trace'][r['cut']:][:r['length']]
            revised = next((i for i,t in enumerate(v) if t['effect']['n']),len(v))
            deadline,full = [min(len(v),int(np.floor(r['h']-end))+1) for end in (-.5,fit.END)]
            stops = [revised,deadline,full]
            paths = np.stack([r['commands'][0],*[tape(r,np.array(trained['weights']),s) for s in stops]])
            hits = test(r['params'],paths)
            _,n,rough = fit.evaluate(test,r,paths)
            item = dict(seed=r['seed'],ratio=r['ratio'],level=r['level'],stops=stops,
                        returns=n.sum(axis=1).tolist(),rough=rough.tolist(),
                        contacts=[a[a[:,3]>0][:3].tolist() for a in hits])
            if r['ratio']>=.64:
                item['best'] = [search(test,r,paths[-1],s) for s in (0,revised,deadline)]
            rows.append(item)
    return rows,process_time()-start


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        output,cpu = zip(*pool.map(run,range(4)))
    rows = sum(output,[])
    numbers = np.array([r['returns'] for r in rows])
    print('second / pair', (numbers>=1).sum(axis=0),(numbers==2).sum(axis=0))
    for r in rows:
        if 'best' in r or len(set(r['returns']))>1:
            print(r['seed'],round(r['ratio'],3),r['level'],r['returns'],r.get('best'))
    files = {Path(__file__),Path(__file__).with_name('pair_lift.py'),fit.WEIGHTS,ROOT/'PROTOCOL.md',
             *map(Path,json.loads(fit.WEIGHTS.read_text())['pins'])}
    d = dict(rows=rows,cpu=process_time()-start+sum(cpu),pins={str(p.resolve().relative_to(Path.cwd())):
             sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
