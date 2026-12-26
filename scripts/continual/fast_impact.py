"""CL1277. Offline simulation of direct-joint branches from an observed start."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic,process_time
from unittest.mock import patch

import numpy as np

from . import early_control as base, cycle_reach as reach, elbow_play as shaped

ROOT = Path('artifacts/cl1277_fast_impact')
CPP = Path(__file__).with_suffix('.cpp')
HERE = CPP.parent
STEP = base.STEP
FIT = ROOT.parent/'cl1271_response_shape/results.json'
SOURCES = dict(online=shaped,balanced=base.run)


def constants():
    code = """const {ready}=require('./scripts/continual/delayed_contacts.cjs');
    const {wave}=require('./scripts/continual/recorded_motion.cjs');
    console.log(JSON.stringify({ready,wave:wave.map(x=>[x.t,...x.x])}));"""
    out = json.loads(subprocess.check_output(['node','-e',code]))
    source = (HERE/'action_identity.cjs').read_text()
    out['coef'] = json.loads(re.search(r'const coef=(\[.*?\]);',source,re.S)[1])
    assert len(out['coef'])==26
    return out


def parameters(r,setup,constant,k,g):
    w = np.array(json.loads(FIT.read_text())['fits']['elbow' if k=='online' else 'original'])
    if base.play.job.run.alternate(g):
        w = w[[1,0,2]]
    assert len(setup['modes'])==2 and not setup['hits']
    return np.concatenate([np.ravel(a) for a in (constant['ready'],constant['coef'],w,constant['wave'],
        r['sign'],setup['at'],setup['angle'],setup['level'],np.asarray(setup['origin'])/STEP,
        setup['ball'],setup['velocity'],setup['normal'],setup['face'],setup['z'],setup['modes'])]).tolist()


@contextmanager
def runtime():
    with TemporaryDirectory() as directory:
        path = Path(directory)/'impact.so'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-shared','-fPIC',str(CPP),
                        '-o',str(path)],check=True)
        fn = ct.CDLL(str(path)).impact
        vec = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        fn.argtypes = [vec,vec,ct.c_int,ct.c_int,ct.c_int,vec]
        fn.restype = None
        def simulate(params,commands,limit=16):
            s,u = (np.ascontiguousarray(x,dtype=np.float64) for x in (params,commands))
            if (s.shape!=(138,) or u.ndim!=3 or u.shape[2]!=5 or not np.isfinite(u).all()
                    or not np.isfinite(s).all() or np.any(np.diff(s[58:106:4])<=0) or not 1<=limit<=64):
                raise ValueError('Invalid physical branch')
            n,length,_ = u.shape
            out = np.zeros((n,limit,5))
            fn(s,u,n,length,limit,out)
            return out
        yield simulate


def values(hits):
    return [[h[k] for k in ('speed','rise','radius','time','z')] for h in hits]


def perturb(r,cut):
    origin = np.rint(np.array(r['prefix']['origin'])/STEP).astype(int)
    u = np.rint(np.asarray([t['issued'] for t in r['trace']])/STEP).astype(int)
    end = next((i for i,t in enumerate(r['trace']) if t['stopped']),len(u))
    for sign in (-1,1):
        yield base.edit(u,origin,cut,(sign,-sign,sign),end)


def capture(job):
    k,g = job
    start = process_time()
    src = SOURCES[k]
    rows = [r for r in base.sim.play.read(src.path(g)) if r['role']==k and r['offer']<8]
    records = json.loads((src.ROOT/'results.json').read_text())['groups'][k][8*g:8*g+8]
    constant = constants()
    output,todo = [],[]
    def design(r,rec):
        cut = next((i for i,t in enumerate(r['trace']) if t['started']),None)
        info = dict(seed=r['seed'],level=r['level'],cuts=[],panel=k,group=g)
        output.append(info)
        msg = dict(origin=r['prefix']['origin'],commands=[t['issued'] for t in r['trace']],edits=[],
                   before=[t['issued'] for t in r['warm']+r['idle']+r['prefix']['prep']])
        if cut is not None:
            assert cut>=16 and all(t['issued']==msg['origin'] for t in r['trace'][:cut])
            options = list(perturb(r,cut))
            info['cuts'].append(dict(cut=cut))
            msg['edits'].append(dict(cut=cut,options=options))
            stop = next((i for i,t in enumerate(r['trace']) if t['stopped']),len(r['trace']))
            seq = np.array([msg['commands'][cut:],*options])/STEP
            assert (seq==np.rint(seq)).all()
            info.update(cut=cut,length=stop-cut,commands=seq.astype(int).tolist(),checks=[values(r['contacts'])])
            todo.extend([(info,r)]*len(options))
        return dict(cuts=info['cuts'],n=0),msg
    def evaluate(w,at,tape,_):
        info,r = todo.pop(0)
        fork = base.fork(w)
        state = reach.pack(fork,r,r['trace'][info['cut']],info['cut'])
        info['params'] = parameters(r,state,constant,k,g)
        for i,steps in enumerate(tape):
            fork.advance(at+i,steps)
        info['checks'].append(values(fork.hits))
    original = subprocess.check_output
    def dispatch(args,**kwargs):
        if k=='online' and args==['node',base.SCRIPT]:
            args = ["node","-r","./scripts/continual/fast_impact.cjs",base.SCRIPT]
        return original(args,**kwargs)
    with (patch.object(base,'design',design),patch.object(base,'evaluate',evaluate),
          patch.object(subprocess,'check_output',dispatch)):
        base.build(g,rows,records)
    assert not todo
    for s in output:
        del s['cuts']
    cpu = resource.getrusage(resource.RUSAGE_CHILDREN)
    return output,process_time()-start+cpu.ru_utime+cpu.ru_stime


def verify(simulate,rows):
    comparisons = []
    for r in rows:
        if 'params' not in r:
            continue
        pred = simulate(r['params'],r['commands'])
        for i,(p,c) in enumerate(zip(pred,r['checks'],strict=True)):
            a = p[p[:,3]>0]
            np.testing.assert_allclose(a,c,rtol=0,atol=1.e-7,err_msg=str((r['seed'],i)))
            comparisons.append(float(abs(a-c).max()))
    return dict(branches=len(comparisons),worst=max(comparisons))


def main():
    jobs = [(k,g) for k in SOURCES for g in range(4)]
    with ProcessPoolExecutor(4) as pool:
        data,cost = zip(*pool.map(capture,jobs))
    rows = sum(data,[])
    with runtime() as simulate:
        check = verify(simulate,rows)
        r = next(r for r in rows if 'params' in r)
        cmd = np.tile(r['commands'],(1000,1,1))
        start = monotonic()
        simulate(r['params'],cmd)
        check['per_second'] = len(cmd)/(monotonic()-start)
    files = {Path(__file__),CPP,CPP.with_suffix('.cjs'),FIT,ROOT/'PROTOCOL.md',base.SCRIPT,
             Path(base.__file__),Path(reach.__file__),HERE/'action_identity.cjs',HERE/'repeat_settling.cjs',
             HERE/'recorded_motion.cjs',HERE/'elbow_actuator.cjs'}
    for s in SOURCES.values():
        files.add(s.ROOT/'results.json')
        files.update(s.path(g) for g in range(4))
    result = dict(rows=rows,checks=check,cpu=sum(cost)+process_time(),
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(check,result['cpu'])


if __name__=='__main__':
    main()
