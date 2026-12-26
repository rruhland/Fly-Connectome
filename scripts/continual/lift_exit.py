"""CL1333. Inspect crossings and intervention authority after a strong commanded lift."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from .lift_exit_start import ROOT,DATA,fork
from . import pair_window as win

CASES = ('observed','no_spin','flat','side_rest','pitch_rest','side_search')


def instrument():
    # The first 16 slots keep the standard five hit fields. Additional slots
    # report horizontal offsets and face coordinates even at the first miss.
    src = fork.source()
    key = 'if(r>.076) return count;'
    assert src.count(key)==1
    return src.replace(key,'''if (count<16) {
        double *a=hits+5*(count+16);
        a[0]=off[0]; a[1]=off[1]; a[2]=r; a[3]=next[0]; a[4]=next[1];
    }
    '''+key).replace('if(count>=limit)', 'if(count>=16)')


def pan(r):
    # Smooth bounded changes, arbitrary sign. Search for best centered third.
    u = np.array(r['commands'][0])
    lo,hi = r['lock'],r['length']
    p = np.array(r['params'])
    o = p[110:115].astype(int)
    rng = np.random.default_rng(1333000+r['seed'])
    n = 768
    steps = np.diff(u,axis=0,prepend=o[None])
    target = np.broadcast_to(steps,(n,*u.shape)).copy().astype(float)
    knots = rng.normal(size=(n,8,2))*rng.uniform(1,7,(n,1,2))
    for j in range(lo,hi):
        i = min((j-lo)//3,6)
        a = ((j-lo)%3)/3
        target[:,j,[0,4]] = (1-a)*knots[:,i]+a*knots[:,i+1]
    x = win.pair_lift.viable(u,o,hi,target)
    x[:,:,1:4] = u[:,1:4]
    assert np.all(x[:,:lo]==u[:lo])
    return np.concatenate([u[None],x])


def branch(test,r,name):
    p = np.array(r['params'])
    u = np.array(r['commands'][:1])
    if name=='no_spin':
        p[-4:-1] = 0
    if name=='flat':
        p[108] = 0
        # Level the initial normal and preserve flex along the replacement axis.
        n = p[121:124].copy()
        y = np.arcsin(n[1])-r['params'][108]
        p[121:124] = [np.cos(y)*n[0]/np.hypot(n[0],n[2]),np.sin(y),np.cos(y)*n[2]/np.hypot(n[0],n[2])]
        p[124:127] += (p[121:124]-n)*(p[126]-p[127])/n[2]
    if name=='side_rest':
        u[:,:,[0,4]] = p[[110,114]]
    if name=='pitch_rest':
        u[:,:,1:4] = p[111:114]
    if name=='side_search':
        u = pan(r)
    h = test(p,u,32)
    a = h[:,1:3]
    run = np.cumprod((a[:,:,0]>.05)&(a[:,:,1]>=.045),axis=1)
    j = int((run.sum(axis=1)*2+(a[:,:,3]>0).sum(axis=1)-a[:,:,2].sum(axis=1)).argmax())
    trace = h[j,:16]
    if name=='observed':
        np.testing.assert_allclose(trace[trace[:,3]>0],r['checks'][0],atol=1.e-7,rtol=0)
    return dict(crossings=h[j,16:][h[j,16:,2]>0].tolist(),hits=trace[trace[:,3]>0].tolist(),
                run=int(run[j].sum()),index=j)


def worker(rows):
    start = process_time()
    results = []
    code = instrument()
    with ExitStack() as stack:
        tests = win.shocks(stack)
        with patch.object(fork,'source',lambda:code):
            observe = stack.enter_context(fork.runtime())
        for r in rows:
            if 'params' not in r:
                continue
            item = dict(seed=r['seed'],level=r['level'])
            for name in CASES:
                item[name] = branch(observe,r,name)
            if item['observed']['run']:
                p = np.array(r['params'])
                y,n,out = win.score(tests,p,np.array(r['commands'][:1]))
                late = int(np.ceil(out[0,1,3]*30-p[107]-1.e-8))
                base = dict(value=float(y[0]),runs=n[0].tolist(),hits=out[0,:3].tolist())
                for name,lock in dict(start=r['lock'],after=late).items():
                    item[name] = win.search(tests,r,lock,base)
            results.append(item)
    return results,process_time()-start


def main():
    start = process_time()
    d = json.loads(DATA.read_text())
    with ProcessPoolExecutor(4) as pool:
        packs,cpu = zip(*pool.map(worker,[d['rows'][i::4] for i in range(4)]))
    rows = sorted(sum(packs,[]),key=lambda r:r['seed'])
    stats = {}
    baseline = {r['seed'] for r in rows if r['observed']['run']}
    for k in CASES:
        wins = {r['seed'] for r in rows if r[k]['run']}
        stats[k] = dict(wins=len(wins),gained=sorted(wins-baseline),lost=sorted(baseline-wins),
                        third=sum(len(r[k]['hits'])>=3 for r in rows),
                        follow=sum(len(r[k]['hits'])>=3 and r[k]['run']>0 for r in rows),
                        pairs=sum(r[k]['run']==2 for r in rows))
        print(k,stats[k])
    for k in ['start','after']:
        stats[k] = dict(nominal=[r['seed'] for r in rows if k in r and r[k]['runs'][0]==2],
                        robust=[r['seed'] for r in rows if k in r and min(r[k]['runs'])==2])
        print(k,stats[k])
    files = {Path(__file__),DATA,ROOT/'SEARCH.md',Path(win.__file__),Path(win.pair_lift.__file__),*map(Path,d['pins'])}
    result = dict(rows=rows,stats=stats,cpu=process_time()-start+sum(cpu),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
