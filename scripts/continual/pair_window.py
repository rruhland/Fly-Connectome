"""CL1324. Diagnostic pitch search under uncertain second impacts. No player imports this."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np

from .desk_motion import DATA, fork, logs, tangent
from . import pair_lift

ROOT = Path('artifacts/cl1324_lift_window')
SHOCK = (0.,-.06,.06)


def rigid(p,u,sign):
    # Relative commands at six writes from rest. Same 96% delay as the fork.
    gains = np.array(p[31:58]).reshape(3,9)
    wave = np.array(p[58:106]).reshape(12,4)
    d = np.diff(u,axis=0,prepend=np.zeros((1,3)))
    q = np.sum(d[::-1].T*(.96*np.column_stack([np.zeros(3),gains[:,:5]])+.04*gains[:,:6]),axis=1)
    travel = 0
    for j,step in enumerate(d[:,0]):
        if step*travel<=0:
            if abs(travel)>=4:
                age = (6-j-.21)*1000/30
                q += sign*np.sign(travel)*np.array([np.interp(age,wave[:,0],a) for a in wave[:,1:].T])/fork.sim.STEP
                break
            travel = 0
        travel += step
    return float(q@tangent.LEVER*fork.sim.STEP)


def replay(d):
    rows = d['rows']
    recorded = logs.recorded()
    assert sha256(recorded.encode()).hexdigest()==d['recordings'][logs.SOURCE]
    out = []
    for key,tape in logs.read(StringIO(recorded)):
        if key not in d['stats']['desk']:
            continue
        u = np.rint(np.array([t[1] for t in tape[:6]])/fork.sim.STEP)
        for r in rows[::8]:
            p = r['params']
            out.append(dict(id=key,group=r['group'],actual=d['stats']['desk'][key]['encoder200'],
                            quiet=rigid(p,u,0),signed=rigid(p,u,p[106])))
    simulated = []
    for r in rows:
        p = r['params']
        u = np.array(r['commands'][0][:6])[:,1:4]-p[111:114]
        simulated.append(dict(id=r['seed'],actual=d['stats']['sim'][str(r['seed'])]['encoder200'],
                              quiet=rigid(p,u,0),signed=rigid(p,u,p[106])))
    for table in (out,simulated):
        print('lift',np.median([[r[k] for k in ('actual','quiet','signed')] for r in table],axis=0),
              'error',np.median([[abs(r[k]-r['actual']) for k in ('quiet','signed')] for r in table],axis=0))
    return dict(desk=out,sim=simulated)


def shocks(stack):
    code = fork.source()
    key = 'auto hit=hits+5*count++;'
    assert code.count(key)==1
    tests = []
    for dv in SHOCK:
        with patch.object(fork,'source',lambda:code.replace(key,f'if(count==1) v[2]+={dv};\n'+key)):
            tests.append(stack.enter_context(fork.runtime()))
    return tests


def score(tests,p,u):
    out = [test(p,u) for test in tests]
    scores,runs,_ = map(np.array,zip(*(pair_lift.evaluate(y,u,p[110:115]) for y in out)))
    return scores.min(axis=0)+.15*scores.mean(axis=0),runs.T,out[0]


def propose(d,actual,o,start,stop):
    u = np.broadcast_to(actual,(len(d),*actual.shape)).copy()
    prev = actual[start-1] if start else o
    v = prev-(actual[start-2] if start>=2 else o)
    for j in range(start,stop):
        a = np.clip(np.rint(d[:,j]),np.maximum(-8,v-8),np.minimum(8,v+8))
        u[:,j] = np.clip(prev+a,np.maximum(-34,o-34),np.minimum(34,o+34))
        v,prev = u[:,j]-prev,u[:,j]
    u[:,stop:] = u[:,stop-1:stop]
    u[:,:,[0,4]] = actual[:,[0,4]]
    return u


def search(tests,r,lock,baseline):
    p = np.array(r['params'])
    actual = np.array(r['commands'][0])
    o = np.rint(p[110:115]).astype(int)
    best = dict(baseline,lock=lock)
    if lock is None or lock>=r['length'] or min(best['runs'])==2:
        return best
    rng = np.random.default_rng(1324000+r['seed']+100*lock)
    elite = actual[None]
    for _ in range(12):
        pool = np.diff(elite,axis=1,prepend=np.broadcast_to(o,(len(elite),1,5)))
        d = pool[rng.integers(len(pool),size=64)].astype(float)
        z = rng.normal(size=(64,len(actual),4))
        z[:,1:-1] = .4*(z[:,:-2]+2*z[:,1:-1]+z[:,2:])
        d[:,:,1:4] += rng.choice([1.,3.,6.],(64,1,1))*(z[:,:,:3]+z[:,:,3:])
        d[:len(pool)] = pool
        u = propose(d,actual,o,lock,r['length'])
        assert np.all(u[:,:lock]==actual[:lock])
        assert abs(u).max()<=34 and abs(u-o).max()<=34
        v = np.diff(u,axis=1,prepend=np.broadcast_to(o,(len(u),1,5)))
        assert abs(v).max()<=8 and abs(np.diff(v,axis=1,prepend=np.zeros((len(u),1,5)))[:,lock:,1:4]).max()<=8
        y,n,out = score(tests,p,u)
        order = np.argsort(-y,kind='stable')
        j = order[0]
        if y[j]>best['value']:
            best = dict(value=float(y[j]),runs=n[j].tolist(),lock=lock,commands=u[j].tolist(),hits=out[j,:3].tolist())
        if min(best['runs'])==2:
            break
        unique = np.unique(y[order],return_index=True)[1]
        elite = u[order[np.sort(unique)[:8]]]
    return best


def run(g):
    start = process_time()
    rows = []
    with ExitStack() as stack:
        tests = shocks(stack)
        for r in json.loads(DATA.read_text())['rows'][8*g:8*g+8]:
            p = np.array(r['params'])
            y,n,out = score(tests,p,np.array(r['commands'][:1]))
            np.testing.assert_allclose(out[0,:min(3,len(r['checks'][0]))],r['checks'][0][:3],atol=1.e-7,rtol=0)
            if not n[0,0] or not out[0,2,3]:
                continue
            v = r['effects']
            revision = next((i for i,t in enumerate(v) if t['n']),None)
            cue = next((i for i,t in enumerate(v) if t['n']>=2 or (t['n'] and t['cue'])),None)
            late = int(np.ceil(out[0,1,3]*30-p[107]-1.e-8))
            item = dict(seed=r['seed'],level=r['level'],center=bool(out[0,2,2]<=.05))
            base = dict(value=float(y[0]),runs=n[0].tolist(),hits=out[0,:3].tolist())
            item['original'] = base
            for name,lock in dict(start=0,revision=revision,after=late,cue=cue).items():
                item[name] = search(tests,r,lock,base)
            rows.append(item)
    return rows,process_time()-start


def main():
    start = process_time()
    d = json.loads(DATA.read_text())
    same = replay(d)
    with ProcessPoolExecutor(4) as pool:
        groups,cpu = zip(*pool.map(run,range(4)))
    rows = sum(groups,[])
    for r in rows:
        print(r['seed'],r['level'],r['center'],*[min(r[k]['runs']) for k in ('original','start','revision','after','cue')])
    files = {Path(__file__),Path(pair_lift.__file__),ROOT/'PROTOCOL.md',DATA,*map(Path,d['pins'])}
    record = dict(rows=rows,replay=same,cpu=process_time()-start+sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(record,allow_nan=False)+'\n')
    print(record['cpu'])


if __name__=='__main__':
    main()
