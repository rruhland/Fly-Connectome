"""CL1340. Offline pitch authority up to the first visible drift of a new flight."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from . import exchange_start as data, pair_window as win

ROOT = Path('artifacts/cl1340_drift_window')


def times(v):
    high = False
    low = drift = None
    for j,t in enumerate(v):
        for s in t['obs']['samples']:
            if s is None:
                continue
            if high and s.get('vz') is not None and s['vz']>.05 and low is None:
                low = j
            if s.get('vz') is not None and s['vz']<-.35:
                high = True
        if t['obs']['drift']['vy'] is not None and drift is None:
            drift = j
    return dict(start=0,up=low,drift=drift)


def run(g):
    start = process_time()
    out = []
    with patch.object(data.run,'MODE','initial'):
        hist = data.run.play.sim.play.read(data.run.path(g))
    rows = json.loads(data.DATA.read_text())['rows'][8*g:8*g+8]
    with ExitStack() as stack:
        tests = win.shocks(stack)
        score = win.score
        def ordered(tests,p,u):
            y,n,h = score(tests,p,u)
            return y+10*n.min(axis=1)+2*n[:,0],n,h
        for r,t in zip(rows,hist[:8],strict=True):
            assert t['seed']==r['seed']
            if 'params' not in r:
                continue
            p = np.array(r['params'])
            y,n,h = ordered(tests,p,np.array(r['commands'][:1]))
            np.testing.assert_allclose(h[0,h[0,:,3]>0],r['checks'][0],atol=1.e-7,rtol=0)
            base = dict(value=float(y[0]),runs=n[0].tolist(),hits=h[0,:3].tolist())
            tape = t['trace'][r['cut']:][:r['length']]
            item = dict(seed=r['seed'],level=r['level'],offer=r['offer'],original=base)
            with patch.object(win,'score',ordered):
                for name,lock in times(tape).items():
                    item[name] = win.search(tests,r,lock,base)
            out.append(item)
    return out,process_time()-start


def main():
    start = process_time()
    with ProcessPoolExecutor(4) as pool:
        packs,cost = zip(*pool.map(run,range(4)))
    rows = sum(packs,[])
    stats = {}
    for k in ('original','start','up','drift'):
        s = {}
        for name,block in [('all',rows),('changed',[r for r in rows if 3<=r['offer']<6]),
                           ('low',[r for r in rows if r['level']<.6])]:
            a = np.array([r[k]['runs'] for r in block])
            n = a.min(axis=1)
            old = np.array([min(r['original']['runs']) for r in block])
            s[name] = dict(n=len(block),nominal=int(a[:,0].sum()),robust=int(n.sum()),
                           pairs=int((n==2).sum()),loss=int(np.maximum(old-n,0).sum()),
                           seen=sum(r[k].get('lock') is not None for r in block))
        stats[k] = s
        print(k,s)
    source = data.ROOT/'results.json'
    files = {source,ROOT/'PROTOCOL.md',Path(__file__),Path(win.__file__),Path(win.pair_lift.__file__),
             *map(Path,json.loads(source.read_text())['pins'])}
    d = dict(rows=rows,stats=stats,cpu=process_time()-start+sum(cost),pins={
        str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
