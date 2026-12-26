"""CL1369. Compare earlier movement in an offline physics search only."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import pair_window as win
from .release_runway import DATA,ROOT


def branch(tests,r):
    p = np.array(r['params'])
    y,n,out = win.score(tests,p,np.array(r['commands'][:1]))
    base = dict(value=float(y[0]),runs=n[0].tolist(),hits=out[0,:3].tolist())
    item = dict(seed=r['seed'],level=r['level'],actual=base)
    for mode,lock in [('gate',r['lock']),('ideal',0)]:
        best = win.search(tests,r,lock,base)
        if 'commands' in best:
            u = np.array(best['commands'])
            assert np.array_equal(u[:lock],np.array(r['commands'][0])[:lock])
            layers = [test(p,u[None])[0,:3] for test in tests]
            for a,b in zip(layers,best['runs'],strict=True):
                assert int(np.cumprod((a[1:,0]>.05)&(a[1:,1]>=.045)).sum())==b
        item[mode] = best
    return item


def work(rows):
    start = process_time()
    with ExitStack() as stack:
        tests = win.shocks(stack)
        output = [branch(tests,r) for r in rows if 'params' in r]
    return output,process_time()-start


def summary(rows):
    scores = {}
    for key in ('actual','gate','ideal'):
        runs = np.array([r[key]['runs'] for r in rows])
        scores[key] = dict(power=int((runs[:,0]>=1).sum()),
                           pair=[r['seed'] for r in rows if r[key]['runs'][0]==2],
                           robust=[r['seed'] for r in rows if min(r[key]['runs'])==2],
                           weaker=float(np.median([min(t[1] for t in r[key]['hits'][1:]) for r in rows])))
    return scores


def main():
    start = process_time()
    src = json.loads(DATA.read_text())
    with ProcessPoolExecutor(4) as pool:
        parts,cpu = zip(*pool.map(work,[src['rows'][i::4] for i in range(4)]))
    rows = sorted(sum(parts,[]),key=lambda r:r['seed'])
    stats = {k:summary([r for r in rows if r['level']==k]) for k in [.54,.61]}
    files = {DATA,Path(__file__),Path(win.__file__),Path(win.pair_lift.__file__),*map(Path,src['pins'])}
    d = dict(rows=rows,stats=stats,cpu=process_time()-start+sum(cpu),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(stats,d['cpu'])


if __name__=='__main__':
    main()
