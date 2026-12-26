"""CL1608. Chronological, batched practice with quantized encoder feedback."""
from contextlib import contextmanager
import ctypes as ct
import gzip
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from . import recurrent_drive as prior
from .recurrent_drive import fit, ref, src, law, fork, brake, STEP, TRAIN, SIGNS, audit

ROOT = Path('artifacts/cl1608_drive_loop')
CPP = Path(__file__).with_suffix('.cpp')
BASE = TRAIN/'fit.json'
POLICIES = ('free','cap','decelerate')
LEARNING = ('carry','snapshot','fixed','reset','latest')


def start(batch):
    model = brake.response.Profile().model
    return np.repeat(np.r_[model.w,model.p.ravel()][None],batch,axis=0)


def ages(z):
    last = -np.inf
    for t in z['trace']:
        obs = t['obs']
        for v in obs['samples']:
            if v is not None:
                last = v['t']
        dt = obs['now']+.5-last
        if t['choice']:
            assert -1.e-8<=dt<=.12000001
        yield dt


def example(r,z,n,screen,w):
    e = fit.fit.episode(r,z,n,screen)
    lo,hi = r['start'],r['stop']
    if lo is not None:
        frames = z['trace'][16+lo:16+hi]
        t = len(frames)
        age = np.asarray(list(ages(z))[16+lo:16+hi])
        assert age[-1]>.120-1/30
        limit = [4 if a['choice']['period'] is not None else 7 for a in frames]
        x = np.zeros((t,35))
        x[:,0],x[:,1] = limit,age
        for k,a in enumerate(frames):
            c,b = a['choice'],a['opening']
            def raw(response):
                return fit.input_vector(c['originalH'],b['rise']/b['ratio'],np.full(3,response),
                                        c['ratio'],e['origin'],c['ratio']!=.55)@w
            x[k,2::11] = raw(.45)
            x[k,3::11] = raw(.77)-x[k,2::11]
        e.update(x=x,frames=frames)
    else:
        e.update(x=np.zeros((0,35)),frames=[])
    return e


def histories(files,screen):
    files.append(BASE)
    w = np.array(json.loads(BASE.read_bytes())['models']['free']['w'])
    for n,b,path in fit.prev.batches(files,screen):
        files.append(path)
        rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        out = [example(r,z,n,screen,w) for r,z in zip(b,rows,strict=True)]
        assert len({r['group'] for r in b})==1 and b[0]['offer']==0
        yield out


@contextmanager
def runtime():
    with TemporaryDirectory() as directory:
        shared = Path(directory)/'drive.so'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-fno-strict-aliasing',
                        '-fPIC','-shared',str(CPP),'-o',str(shared)],check=True)
        fn = ct.CDLL(str(shared)).drive
        vec = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        fn.argtypes = [vec]*5+[ct.c_int]*7
        fn.restype = ct.c_int

        def play(p,e,x,m,policy='cap',learning='carry',detail=False):
            batch = len(m)
            a = np.ascontiguousarray(p,dtype=float)
            t = len(e['tape'])
            lo,hi = e['r']['start'],e['stop']
            if lo is None:
                lo = hi = t
            if a.shape!=(142,) or not np.isfinite(a).all() or not np.all(np.diff(a[58:106:4])>0):
                raise ValueError('Invalid mechanical response')
            if m.shape!=(batch,600) or not m.flags.writeable or not np.isfinite(m).all():
                raise ValueError('Invalid response memory')
            if x.shape!=(batch,hi-lo,35) or e['tape'].shape!=(t,5) or not 0<=lo<=hi<=t:
                raise ValueError('Invalid motion tape')
            assert np.array_equal(a[111:114],e['origin'])
            tape = np.repeat(e['tape'][None],batch,axis=0)
            receipts = np.zeros((batch,t,9 if detail else 3))
            if learning=='reset':
                m[:] = start(batch)
            mode = dict(carry=0,snapshot=1,fixed=2,reset=0,latest=1)[learning]
            if learning=='latest' and lo<hi:
                # Read the last complete response while acquiring an independent new one.
                shadow = start(batch)
                current = m[:,0:24].reshape(batch,3,8)[:,:,:3].sum(2)
                x = x.copy()
                x[:,:,2::11] += x[:,:,3::11]*np.clip((current[:,None,:]-.45)/.32,-1.5,1.5)
                x[:,:,3::11] = 0.
                m[:] = shadow
            rc = fn(a,np.ascontiguousarray(x,dtype=float),tape,m,receipts,batch,t,lo,hi,
                    POLICIES.index(policy),mode,int(detail))
            if rc or not np.isfinite(tape).all():
                raise ValueError('Infeasible pitch acceleration')
            return tape,receipts
        yield play


def sources():
    return [Path(__file__),CPP,BASE,brake.response.PRIOR,*(Path(m.__file__) for m in
          (prior,prior.cross_axis,brake,brake.active,brake.response,fit,fit.fit,fit.prev,ref,
           fork,law,audit,audit.archive,audit.archive.motion,src)),fork.CONTACT,fork.sim.CPP]


def play_case(play,sim,e,m,sign,policy,control):
    r,k,hi = e['r'],e['r']['start'],e['stop']
    p = np.array(r['params'])
    p[106] = sign
    u,q = play(p,e,e['x'][None],m,policy=policy,detail=True)
    np.testing.assert_allclose(q[0,:,:3],audit.archive.measured(p,u[0])[:-1,1:4],atol=1.e-9,rtol=0)
    if control is not None:
        expected = np.array(control['logs'][SIGNS.index(sign)]).reshape(-1,9)
        if k is not None:
            log = np.column_stack([q[0,k:hi,3:],np.diff(u[0,k-1:hi,1:4],axis=0)])
            np.testing.assert_allclose(log,expected,atol=1.e-8,rtol=0,err_msg=str(r['seed']))
        else:
            assert len(expected)==0
    setting = law.calibration(e['panel'] if e['screen'] else 'constant',p[109],2.,0.)
    y = sim(p,u,setting)
    n = int(fit.prev.count(y,e['deadline'])[0])
    if control is not None:
        assert n==control['signs'][SIGNS.index(sign)]
    arm = dict(hits=n)
    if sign==r['params'][106]:
        end = None
        if k is not None:
            assert np.all(np.abs(np.diff(u[0,k-2:hi,1:4],n=2,axis=0))<=e['x'][:,:1])
            end = int(abs(u[0,hi-1]-u[0,hi-2]).max())
            if policy!='free':
                assert end<=4
        arm.update(motion=audit.motion(p,u[0],k,hi) if k is not None else None,end=end,
                   commands=u[0].astype(int).tolist())
    return arm


def main():
    old = prior.ROOT/'results.json.gz'
    files = [*sources(),old,ROOT/'PROTOCOL.md']
    archived = {(r['panel'],r['seed']):r for r in json.loads(gzip.decompress(old.read_bytes()))['rows']}
    rows = []
    with law.runtime(fork) as sim, runtime() as play:
        for screen in (True,False):
            for history in histories(files,screen):
                sessions = {(s,k):start(1) for s in SIGNS for k in POLICIES}
                for e in history:
                    r,panel = e['r'],e['panel']
                    table = {}
                    for k in POLICIES:
                        control = archived[panel,r['seed']]['table']['carry'] if screen and k=='free' else None
                        a = [play_case(play,sim,e,sessions[s,k],s,k,control) for s in SIGNS]
                        nom = a[SIGNS.index(r['params'][106])]
                        table[k] = dict(nom,signs=[b['hits'] for b in a])
                    rows.append(dict(panel=panel,seed=r['seed'],group=r['group'],offer=r['offer'],
                             start=r['start'],stop=r['stop'],age=e['x'][:,1].tolist(),table=table))
                print(panel,r['group'],ref.job.cpu(),flush=True)
    assert len(rows)==104
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(pins=src.pins(files),rows=rows,cpu=ref.job.cpu()),
                   allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
