"""CL1294. Offline-only CL1293 fork including tangential impulse and rotation."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np
from . import sliding_drop as run, fast_impact as sim, energy_paths as search

ROOT = Path('artifacts/cl1294_sliding_impact')
CONTACT = Path(__file__).with_suffix('.inc')


def source():
    # Keep the pinned CL1277 arm, flex, reversal disturbance and timing intact.
    src = sim.CPP.read_text()
    replacements = {'Mode modes[2];':'Mode modes[2]; V spin; double mu;',
                    '+1+10)*sizeof(double)':'+1+10+4)*sizeof(double)',
                    'V p=s.p,v=s.v':'V spin=s.spin,p=s.p,v=s.v',
                    'v=v-n*((1+s.elastic)*approach);':
                        'v=v-n*((1+s.elastic)*approach);\n'+CONTACT.read_text()}
    for old,new in replacements.items():
        assert src.count(old)==1
        src = src.replace(old,new)
    return src


@contextmanager
def runtime():
    with TemporaryDirectory() as directory:
        path = Path(directory)/'slide.so'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',
                        '-x','c++','-','-o',str(path)],input=source(),text=True,check=True)
        fn = ct.CDLL(str(path)).impact
        vec = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        fn.argtypes = [vec,vec,ct.c_int,ct.c_int,ct.c_int,vec]
        fn.restype = None
        def simulate(params,commands,limit=16):
            s,u = (np.ascontiguousarray(x,dtype=np.float64) for x in (params,commands))
            if (s.shape!=(142,) or u.ndim!=3 or u.shape[2]!=5 or not np.isfinite(u).all()
                    or not np.isfinite(s).all() or np.any(np.diff(s[58:106:4])<=0)
                    or s[-1]<0 or not isinstance(limit,int) or not 1<=limit<=64):
                raise ValueError('Invalid sliding branch')
            n,length,_ = u.shape
            out = np.zeros((n,limit,5))
            fn(s,u,n,length,limit,out)
            return out
        yield simulate


def capture(g):
    original = sim.parameters
    def parameters(r,setup,constant,k,group):
        return [*original(r,setup,constant,k,group),*run.spin(r['seed']),run.FRICTION[group]]
    with (patch.dict(sim.SOURCES,online=run),patch.object(sim.base,'run',run),
          patch.object(sim,'parameters',parameters)):
        return sim.capture(('online',g))


def verify(test,rows):
    errors = []
    contacts = 0
    for r in rows:
        if 'params' not in r:
            continue
        pred = test(r['params'],r['commands'])
        for p,c in zip(pred,r['checks'],strict=True):
            a = p[p[:,3]>0]
            b = np.array(c).reshape(-1,5)
            np.testing.assert_allclose(a,b,rtol=0,atol=1.e-7,err_msg=str(r['seed']))
            errors.append(float(abs(a-b).max(initial=0)))
            contacts += len(a)
    return dict(branches=len(errors),contacts=contacts,worst=max(errors))


def probe(batch):
    start = process_time()
    with runtime() as test:
        for r in batch:
            if 'params' not in r:
                continue
            measures = dict(actual=dict(commands=r['commands'][0]),
                            free=search.search(test,r,False),locked=search.search(test,r,True))
            for a in measures.values():
                u = np.array([a['commands']])
                a['changes'] = {}
                for key in ('same','still','reverse','near','other'):
                    p = np.array(r['params'])
                    if key=='still':
                        p[-4:-1] = 0
                    if key=='reverse':
                        p[-4:-1] *= -1
                    if key=='near':
                        p[-4:-1] *= .85
                    if key=='other':
                        p[109] = run.LEVEL[1-int(p[109]==run.LEVEL[1])]
                    out = test(p,u)
                    _,n,rough = search.score(out,u,p[110:115])
                    a['changes'][key] = int(n[0])
                    if key=='same':
                        a.update(rough=float(rough[0]),hits=out[0,out[0,:,3]>0].tolist())
            r.update(measures)
            print(r['seed'],*[a['changes']['same'] for a in measures.values()],flush=True)
    return batch,process_time()-start


def main():
    with ProcessPoolExecutor(4) as pool:
        batches,costs = zip(*pool.map(capture,range(4)))
        with runtime() as test:
            check = verify(test,sum(batches,[]))
        print(check,flush=True)
        done,search_cpu = zip(*pool.map(probe,batches))
    rows = sum(done,[])
    active = [r for r in rows if 'params' in r]
    source = run.ROOT/'results.json'
    files = {Path(__file__),source,CONTACT,ROOT/'PROTOCOL.md',sim.CPP,sim.CPP.with_suffix('.cjs'),
             Path(sim.__file__),Path(search.__file__),Path(sim.base.__file__),Path(sim.reach.__file__),
             sim.base.SCRIPT,sim.FIT,*map(Path,json.loads(source.read_text())['pins'])}
    d = dict(rows=rows,checks=check,inactive=[r['seed'] for r in rows if 'params' not in r],
             stats=search.summary(active),cpu=sum(costs)+sum(search_cpu)+process_time(),
             pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False)+'\n')
    print(d['cpu'])


if __name__=='__main__':
    main()
