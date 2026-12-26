"""CL1278. Training-only search over smooth histories with fixed stop positions."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import fast_impact as sim

ROOT = Path('artifacts/cl1278_energy_paths')
SOURCE = sim.ROOT/'results.json'
BATCH = 192
EPOCHS = 24


def smooth(tape,origin,lock,stop,demand):
    """Project velocities onto viable intervals for a fixed freeze point."""
    out = np.broadcast_to(tape,(len(demand),*tape.shape)).copy()
    endpoint = tape[stop]
    last = tape[lock-1] if lock else origin
    speed = last-(tape[lock-2] if lock>1 else origin)
    lo,hi = np.maximum(origin-34,-34),np.minimum(origin+34,34)
    for j in range(lock,stop):
        # d remaining moves can contribute 8*d in either direction minus
        # any current velocity away from the target (braking takes one tick).
        rem = endpoint-last
        bound = 8*(stop-j-1)
        a,b = rem-bound,rem+bound
        if not bound:
            assert np.all(abs(rem-speed)<=8) and np.all(abs(rem)<=8)
            out[:,j] = endpoint
            last = endpoint
            break
        lower = np.maximum(np.maximum(speed-8,lo-last),np.maximum(-8,np.maximum(a,(a+1)//2)))
        upper = np.minimum(np.minimum(speed+8,hi-last),np.minimum(8,np.minimum(b,b//2)))
        assert np.all(lower<=upper)
        speed = np.clip(np.rint(demand[:,j]).astype(int),lower,upper)
        last = last+speed
        out[:,j] = last
    assert np.all(last==endpoint)
    return out


def score(out,commands,origin):
    speed,rise,radius,time,_ = out[:,1:,:].transpose(2,0,1)
    active = (speed>.05)&(rise>=.045)
    n = np.cumprod(active,axis=1).sum(axis=1)
    i = np.arange(len(n))
    j = np.minimum(n,speed.shape[1]-1)
    at = time[i,j]>0
    short = at*(.12+.14*np.clip(speed[i,j]/.2,-.5,1)+.22*np.minimum(1,rise[i,j]/.045))
    paid = np.arange(speed.shape[1])[None,:]<n[:,None]
    height = np.minimum(1,rise/.16)
    quality = (paid*(height-.4*radius/.076)).sum(axis=1)/np.maximum(n,1)
    acceleration = np.diff(commands,n=2,axis=1,prepend=np.broadcast_to(origin,(len(n),2,5)))
    rough = (acceleration**2).mean(axis=(1,2))
    return n+short+.16*quality-.004*rough,n,rough


def search(simulate,r,locked):
    rng = np.random.default_rng(127800+r['seed'])
    tape = np.array(r['commands'][0])
    origin = np.array(r['params'][110:115],int)
    stop = r['length']
    assert stop<len(tape) and np.all(tape[stop:]==tape[stop])
    first = r['checks'][0][0][3]
    lock = int(np.ceil(30*first-r['params'][107]-1.e-8)) if locked else 0
    assert 0<=lock<stop
    pool = np.diff(tape,axis=0,prepend=origin[None])[None].astype(float)
    progress = []
    for epoch in range(EPOCHS):
        inputs = pool[rng.integers(len(pool),size=BATCH)].astype(float)
        inputs[:len(pool)] = pool
        count = BATCH-len(pool)
        start = rng.integers(lock,stop,(count,1,1))
        length = rng.integers(2,16,(count,1,1))
        t = np.arange(len(tape))[None,:,None]
        mask = (start<=t)&(t<start+length)
        mask[:count//4] = True
        noise = rng.normal(size=(count,len(tape),6))
        noise[:,1:-1] = (noise[:,:-2]+2*noise[:,1:-1]+noise[:,2:])*.4
        edits = noise[:,:,:5]*np.array([.25,.85,.85,.85,.55])
        edits[:,:,1:4] += noise[:,:,5:]
        amp = rng.choice([1.,2.,4.,6.],(count,1,1))
        inputs[len(pool):] += edits*mask*amp
        commands = smooth(tape,origin,lock,stop,inputs)
        out = simulate(r['params'],commands)
        fitness,n,penalty = score(out,commands,origin)
        ranking = np.argsort(-fitness,kind='stable')
        best = ranking[0]
        progress.append(int(n[best]))
        distinct = np.unique(fitness[ranking],return_index=True)[1]
        elite = ranking[np.sort(distinct)[:16]]
        pool = np.diff(commands[elite],axis=1,prepend=np.broadcast_to(origin,(len(elite),1,5)))
    u = commands[best]
    v = np.diff(u,axis=0,prepend=origin[None])
    accel = np.diff(v,axis=0,prepend=np.zeros_like(v[:1]))
    assert abs(accel[lock:]).max()<=8 and abs(v).max()<=8
    assert abs(u-origin).max()<=34 and abs(u).max()<=34
    assert np.array_equal(u[:lock],tape[:lock]) and np.array_equal(u[stop:],tape[stop:])
    hits = out[best]
    if locked:
        np.testing.assert_allclose(hits[0,[0,2,3,4]],np.array(r['checks'][0][0])[[0,2,3,4]],atol=1.e-8)
    return dict(lock=lock,progress=progress,run=int(n[best]),rough=float(penalty[best]),
                hits=hits[hits[:,3]>0].tolist(),commands=u.tolist())


def probe(g):
    start = process_time()
    data = json.loads(SOURCE.read_text())['rows']
    rows = []
    with sim.runtime() as test:
        for r in data:
            if r['panel']!='online' or r['group']!=g or r['level']!=.675:
                continue
            assert 'params' in r
            s = dict(seed=r['seed'],group=g,stop=r['length'])
            measure = dict(actual=dict(commands=r['commands'][0]),free=search(test,r,False),locked=search(test,r,True))
            for key,entry in measure.items():
                u = np.array([entry['commands']])
                entry['changes'] = {}
                for label,e in [('same',.675),('weak',.57),('strong',.775),('nominal',.675)]:
                    params = np.array(r['params'])
                    params[109] = e
                    if label=='nominal':
                        w = np.array(json.loads(sim.FIT.read_text())['fits']['original'])
                        params[31:58] = w[[1,0,2] if g%2 else [0,1,2]].ravel()
                    result = test(params,u)
                    _,length,rough = score(result,u,params[110:115])
                    entry['changes'][label] = int(length[0])
                    if label=='same':
                        entry.update(rough=float(rough[0]),hits=result[0,result[0,:,3]>0].tolist())
                s[key] = entry
            rows.append(s)
            print(g,r['seed'],*[s[k]['changes']['same'] for k in measure],flush=True)
    return rows,process_time()-start


def summary(rows):
    result = {}
    for k in ('actual','free','locked'):
        stats = result[k] = {}
        for label in rows[0][k]['changes']:
            runs = [r[k]['changes'][label] for r in rows]
            stats[label] = dict(total=sum(runs),reach=[sum(n>=j for n in runs) for j in range(1,7)],
                                median=float(np.median(runs)),best=max(runs))
        stats['contacts'] = []
        for i in range(4):
            contacts = [r[k]['hits'][i] for r in rows if len(r[k]['hits'])>i]
            stats['contacts'].append(dict(n=len(contacts),median=np.median(contacts,axis=0).tolist()))
        stats['rough'] = float(np.mean([r[k]['rough'] for r in rows]))
    return result


def main():
    with ProcessPoolExecutor(4) as pool:
        batch,cpu = zip(*pool.map(probe,range(4)))
    rows = sum(batch,[])
    assert len(rows)==16
    files = {Path(__file__),SOURCE,ROOT/'PROTOCOL.md',*map(Path,json.loads(SOURCE.read_text())['pins'])}
    result = dict(rows=rows,stats=summary(rows),cpu=sum(cpu),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
