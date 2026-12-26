"""CL1370. Counterfactual material response after a shared first contact. Offline only."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from .release_runway import DATA,fork
from .release_runway_score import win

ROOT = Path('artifacts/cl1370_repeat_loss')
BRANCHES = ROOT/'branches.json'
DELTA = dict(same=0.,lower=-.1,higher=.1)


def source(delta):
    if not np.isfinite(delta) or abs(delta)>.2:
        raise ValueError('Unexpected branch offset')
    # Change both normal and tangential impulse terms.
    raw = fork.source()
    assert raw.count('(1+s.elastic)')==2
    return raw.replace('(1+s.elastic)',f'(1+s.elastic+(count>0?({float(delta)}):0.))')


def plants(stack):
    tests = {}
    for key,delta in DELTA.items():
        code = source(delta)
        with patch.object(fork,'source',lambda:code):
            tests[key] = win.shocks(stack)
    return tests


def worker(items):
    start = process_time()
    with ExitStack() as stack:
        tests = plants(stack)
        rows = []
        for r,ref in items:
            p = np.array(r['params'])
            u = np.array(r['commands'][:1])
            choices = dict(actual=u[0],same=np.array(ref['gate'].get('commands',u[0])))
            for key in ('lower','higher'):
                y,n,out = win.score(tests[key],p,u)
                best = win.search(tests[key],r,r['lock'],dict(value=float(y[0]),runs=n[0].tolist()))
                choices[key] = np.asarray(best.get('commands',u[0]))
            actions = np.stack(list(choices.values()))
            result = {}
            for key,group in tests.items():
                _,n,out = win.score(group,p,actions)
                first = out[:,0]
                if key=='same':
                    count = len(r['checks'][0])
                    np.testing.assert_allclose(out[0,:count],r['checks'][0],atol=1.e-7,rtol=0)
                    assert n[1].tolist()==ref['gate']['runs']
                    common = first
                np.testing.assert_array_equal(first,common)
                result[key] = {k:dict(runs=a.tolist(),hits=b[:3].tolist()) for k,a,b in zip(choices,n,out,strict=True)}
            rows.append(dict(seed=r['seed'],level=r['level'],result=result,
                             commands={k:v.tolist() for k,v in choices.items()}))
    return rows,process_time()-start


def summarize(rows):
    stats = {}
    for env in DELTA:
        stats[env] = {}
        for motor in ('actual',*DELTA):
            info = [r['result'][env][motor] for r in rows]
            n = np.asarray([v['runs'] for v in info])
            hits = np.asarray([v['hits'] for v in info])
            stats[env][motor] = dict(second=int((n[:,0]>0).sum()),pair=int((n[:,0]==2).sum()),
                robust=int((n.min(axis=1)==2).sum()),speed=float(np.median(hits[:,2,0])),
                rise=float(np.median(hits[:,2,1])),third=int((hits[:,2,3]>0).sum()))
    return stats


def main():
    start = process_time()
    src = DATA.parent/'results.json'
    ref = json.loads(src.read_text())
    by_seed = {r['seed']:r for r in ref['rows']}
    items = [(r,by_seed[r['seed']]) for r in json.loads(DATA.read_text())['rows'] if 'params' in r]
    with ProcessPoolExecutor(4) as pool:
        sets,cpu = zip(*pool.map(worker,[items[i::4] for i in range(4)]))
    rows = sorted(sum(sets,[]),key=lambda r:r['seed'])
    stats = {k:summarize([r for r in rows if r['level']==k]) for k in [.54,.61]}
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,*map(Path,ref['pins'])}
    d = dict(rows=rows,stats=stats,cpu=process_time()-start+sum(cpu),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    BRANCHES.write_text(json.dumps(d,allow_nan=False)+'\n')
    for level,s in stats.items():
        for k,v in s.items():
            print(level,k,[(j,o['second'],o['pair'],o['robust']) for j,o in v.items()])
    print(d['cpu'])


if __name__=='__main__':
    main()
