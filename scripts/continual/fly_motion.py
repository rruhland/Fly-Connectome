"""CL043. Probe FlyVis spatial connectivity with public wrist spot histories."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path('artifacts/cl043_fly_motion')
PLAN = ROOT/'PROTOCOL.md'
GRAPH = Path('scripts/experimental/vendor/flyvis/fib25-fib19_v2.2.json')
HEX = [(u,v) for u in range(-3,4) for v in range(-3,4) if abs(u+v)<=3]
XY = np.array([(u+.5*v,v*np.sqrt(.75)) for u,v in HEX])
SEEDS = range(43001,43006)
PATHS = ([Path(f'artifacts/tt2256_wrist_cross/game-{i}.json.gz') for i in range(8)]
         +[Path(f'artifacts/tt2380_wrist_timing/A{v}-table.json.gz') for v in 'MNOP']
         +[Path(f'artifacts/cl038_visual_transfer/carry-{i}.json.gz') for i in range(4)])


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def rotate(u,v,count):
    for _ in range(count):
        u,v = -v,u+v
    return u,v


def wiring(seed=None):
    graph = json.loads(GRAPH.read_text())
    names = [n['name'] for n in graph['nodes']]
    assert len(names)==65 and len(graph['edges'])==605
    lookup = {pos:i for i,pos in enumerate(HEX)}
    def node(name,site):
        return names.index(name)*len(HEX)+site
    rng = np.random.default_rng(seed) if seed is not None else None
    total = np.zeros(len(names))
    src,dst,weights = [],[],[]
    for edge in graph['edges']:
        turn = rng.integers(6) if rng is not None else 0
        for (du,dv),count in edge['offsets']:
            du,dv = rotate(du,dv,turn)
            total[names.index(edge['tar'])] += count
            for j,(u,v) in enumerate(HEX):
                target = lookup.get((u+du,v+dv))
                if target is not None:
                    src.append(node(edge['src'],j))
                    dst.append(node(edge['tar'],target))
                    weights.append(edge['alpha']*count)
    n = len(names)*len(HEX)
    w = np.asarray(weights)/total[np.array(dst)//len(HEX)]
    matrix = csr_matrix((w.astype(np.float32),(dst,src)),shape=(n,n))
    eyes = [node(k,j) for k in graph['input_units'] for j in range(len(HEX))]
    out = [node('T'+k+c,lookup[(0,0)]) for k in '45' for c in 'abcd']
    return matrix,eyes,out


def unit(x):
    return x/np.maximum(1.e-12,np.linalg.norm(x,axis=1,keepdims=True))


def response(histories,seed=None):
    matrix,eyes,out = wiring(seed)
    result = []
    for i in range(0,len(histories),256):
        h = histories[i:i+256]
        spot = (h-h[:,3:4])/12.
        stim = np.exp(-.5*((spot[:,:,None,:]-XY)**2).sum(3)).astype(np.float32)
        state = np.zeros((matrix.shape[0],len(h)),np.float32)
        for j in range(4):
            for _ in range(2):
                state[eyes] = np.tile(stim[:,j].T,(8,1))
                state = .5*(state+np.tanh(2*(matrix@state)))
        result.append(state[out].T.astype(float))
    return unit(np.vstack(result))


def centers(path):
    with gzip.open(path) as f:
        data = json.load(f)
    if 'records' in data:
        record, = data['records']
        assert len(record['packets'])==(len(record['encoders'])+1)//2
        return [None if p is None else p['center'] for p in record['packets']]
    idx = 0 if path.name.startswith('A') else 2
    return [None if row[idx] is None else row[idx][:2] for row in data['history'][::2]]


def windows(sequence):
    hs,ys,ticks = [],[],[]
    for k in range(3,len(sequence)-1):
        h = sequence[k-3:k+1]
        if any(p is None for p in h):
            continue
        hs.append(h)
        ys.append(sequence[k+1] if sequence[k+1] is not None else [np.nan,np.nan])
        ticks.append(k)
    return np.array(hs),np.array(ys),ticks


def run():
    assert digest(GRAPH)=='bfbb0766251ff09e22723d0ebbf7b14793e70b3ae8ad0eea64eac9d28223351a'
    cases,hs,ys = [],[],[]
    for path in PATHS:
        seq = centers(path)
        h,y,ticks = windows(seq)
        cases.append(dict(path=str(path),frames=len(seq),ticks=ticks,
                          missing_history=len(seq)-4-len(h),missing_target=int(np.isnan(y[:,0]).sum())))
        hs.append(h)
        ys.append(y)
    h,y = np.vstack(hs),np.vstack(ys)
    assert h.shape[1:]==(4,2) and np.isfinite(h).all()
    data = dict(history=h,target=y)
    cpu = {}
    for seed in [None,*SEEDS]:
        start = process_time()
        key = 'fly' if seed is None else str(seed)
        data[key] = response(h,seed)
        cpu[key] = process_time()-start
        print(key,len(h),round(cpu[key],2),flush=True)
    dest = ROOT/'features.npz'
    np.savez_compressed(dest,**data)
    pins = {str(p):digest(p) for p in [PLAN,GRAPH,Path(__file__),*PATHS,dest]}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cases=cases,cpu=cpu),indent=2)+'\n')


if __name__=='__main__':
    run()
