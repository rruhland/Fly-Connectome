"""CL1282. Acquisition and reuse of separate pitch feedback laws on the same public interface."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import range_policy as prior
from .range_policy import sim,teacher

ROOT = Path('artifacts/cl1282_range_library')
SOURCE = prior.ROOT/'results.json'
WIDTH = prior.SIZE


def features(r):
    t = r['trigger']
    tape = np.asarray(r['commands'][0])
    j = t['start']
    origin = np.array(r['params'][111:114])
    u = tape[j-1,1:4]
    du = u-tape[j-2,1:4]
    return np.r_[t['h'],(t['speed']-1.4)/.15,origin.mean()/12,(u-origin)/10,du/8]


def fit(r):
    # Three separate outputs use the same low-dimensional motor coordinates.
    t = r['trigger']
    u = np.array(r['teacher']['commands'])[:,1:4]-np.array(r['params'][111:114])
    rows = []
    for axis in u.T:
        x,y = [],[]
        for j,phase in prior.phases(r):
            x.append(np.r_[prior.basis(phase),axis[j-1]/16,(axis[j-1]-axis[j-2])/8,(t['speed']-1.5)/.3])
            y.append(axis[j]-axis[j-1])
        a = np.array(x)
        rows.append(np.linalg.solve(a.T@a+.15*np.eye(WIDTH),a.T@y))
    return np.array(rows)


def commands(r,weights):
    tape = np.array(r['commands'][0])
    out = np.broadcast_to(tape,(len(weights),*tape.shape)).copy()
    origin = np.array(r['params'][111:114],int)
    lo,hi = np.maximum(-34,origin-34),np.minimum(34,origin+34)
    fixed = (r['trigger']['speed']-1.5)/.3
    for j,t in prior.phases(r):
        u = out[:,j-1,1:4]
        v = u-out[:,j-2,1:4]
        a = (weights[:,:,:-3]@prior.basis(t)+weights[:,:,-1]*fixed+
             weights[:,:,-3]*(u-origin)/16+weights[:,:,-2]*v/8)
        du = np.clip(np.floor(a+.5),np.maximum(-8,v-8),np.minimum(8,v+8))
        out[:,j,1:4] = np.clip(u+du,lo,hi)
    # Only the four-hit prefix is graded. Hold the terminal pitch here so
    # no borrowed pitch movement after the fitted window can earn a hit.
    out[:,j+1:,1:4] = out[:,j:j+1,1:4]
    return out


def score(hits,cmd):
    speed,rise,radius,_,_ = hits[:,1:4].transpose(2,0,1)
    ok = (speed>.05)&(rise>=.045)
    length = np.cumprod(ok,axis=1).sum(axis=1)
    # Reward the weakest of the joint speed and ball rise margins, including
    # distance to the rim. Avoid crediting a long but unpowered bounce.
    shape = np.where(radius>0,.12+.4*np.clip((rise-.045)/.025,-1,1)
                      +.15*np.clip((speed-.05)/.15,-1,1)-.09*radius/.076,-.40)
    rough = np.mean(np.diff(cmd[:,:,1:4],n=2,axis=1)**2,axis=(1,2))
    next_hit = shape[np.arange(len(cmd)),np.minimum(length,2)]
    return length+.45*next_hit+.13*shape.mean(axis=1)-.002*rough,length


def train(r,simulate):
    rng = np.random.default_rng(128200+r['seed'])
    pool = fit(r)[None]
    params = list(teacher.conditions(r))[:6:3]
    record = []
    for _ in range(36):
        n = 192
        w = pool[rng.integers(len(pool),size=n)].copy()
        delta = rng.normal(size=w.shape)
        delta += rng.normal(size=(n,1,WIDTH))
        delta[:,:,-3:] *= .35
        w += delta*rng.choice([.15,.4,1.,2.5],(n,1,1))
        w[:len(pool)] = pool
        cmd = commands(r,w)
        f,l = map(np.array,zip(*(score(simulate(p,cmd),cmd) for p in params)))
        metric = .5*(f.mean(axis=0)+f.min(axis=0))
        rank = np.argsort(-metric,kind='stable')
        ids = np.unique(metric[rank],return_index=True)[1]
        pool = w[rank[np.sort(ids)[:12]]]
        record.append(l[:,rank[0]].tolist())
    return dict(w=pool[0].tolist(),trace=record,x=features(r).tolist(),seed=r['seed'],g=r['group'])


def acquire(g):
    start = process_time()
    with sim.runtime() as simulate:
        trained = [train(r,simulate) for r in prior.load() if r['group']==g and 'teacher' in r]
    return trained,process_time()-start


def choose(x,donors):
    d = np.square(np.subtract([v['x'] for v in donors],x)).sum(axis=1)
    lengths = np.array([min(a['trace'][-1]) for a in donors])
    ranking = np.lexsort((d,-lengths))
    nearest = np.argsort(d,kind='stable')
    among = [i for i in nearest if lengths[i]>=2][:3]
    if not among:
        among = [ranking[0]]
    return dict(close=[int(nearest[0])],rank=[int(ranking[0])],vote=list(map(int,among)))


def assess(r,bank,test):
    donors = [m for m in bank if m['g']!=r['group']]
    own, = [m for m in bank if m['seed']==r['seed']]
    picks = choose(features(r),donors)
    weights = np.array([m['w'] for m in donors])
    vote = weights[picks['vote']].mean(axis=0)
    w = np.concatenate([weights,[own['w'],vote]])
    tape = commands(r,w)
    start = r['trigger']['start']
    assert np.array_equal(tape[0,:start],np.array(r['commands'][0])[:start])
    assert np.max(abs(tape[:,:,1:4]-np.array(r['params'][111:114])))<=34
    assert np.max(abs(tape[:,:,1:4]))<=34
    assert np.max(abs(np.diff(tape[:,:,1:4],axis=1)))<=8
    assert np.max(abs(np.diff(tape[:,start-2:,:][:,:,1:4],axis=1,n=2)))<=8
    tape = np.concatenate([tape,[r['commands'][0]]])
    results = {}
    for name,p in zip(('current','original'),list(teacher.conditions(r))[:6:3],strict=True):
        hits = test(p,tape)
        _,n = score(hits,tape)
        transfers = n[:len(donors)]
        results[name] = dict(ordinary=int(n[-1]),own=int(n[-3]),vote=int(n[-2]),best=int(max(transfers)),
                close=int(n[picks['close'][0]]),rank=int(n[picks['rank'][0]]),
                transferred=transfers.tolist(),hits=hits[-3,1:4].tolist())
    assert [results[k]['own'] for k in results]==own['trace'][-1]
    return dict(g=r['group'],seed=r['seed'],picks=picks,donors=[d['seed'] for d in donors],results=results)


def summary(rows):
    return {label:{key:[sum(r['results'][label][key]>=i for r in rows) for i in (1,2,3)]
            for key in ('ordinary','own','best','close','rank','vote')} for label in ('current','original')}


def main():
    with ProcessPoolExecutor(4) as pool:
        trained,cpu = zip(*pool.map(acquire,range(4)))
    bank = sum(trained,[])
    with sim.runtime() as test:
        rows = [assess(r,bank,test) for r in prior.load() if 'teacher' in r]
    files = {Path(__file__),SOURCE,ROOT/'PROTOCOL.md',*map(Path,json.loads(SOURCE.read_text())['pins'])}
    result = dict(bank=bank,rows=rows,stats=summary(rows),cpu=sum(cpu)+process_time(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['stats'],result['cpu'])


if __name__=='__main__':
    main()
