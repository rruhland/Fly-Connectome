"""Improve a camera-to-joint stroke by alternating local practice and shared fits."""
from pathlib import Path
import multiprocessing as mp
from time import monotonic
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2050_stroke_groups as G
from .tt4_transfer_trial import _hash,_read,_write

F,A,W = G.F,G.A,G.W
H,P,D = G.R.H,F.P,F.D
K,T = H.B.K,H.T
ROOT = Path('artifacts/tt2051_policy_practice')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'motor.npz'
SEED = 20511212
SCALES = (.60,.50,.40,.32,.24)
N = 133
START = 40


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (G,A,W,G.R,H,H.B,K,T,T.C.F.B,D,P,P.E)]
    files += [Path(__file__),G.PLAN,G.R.BANK,K.DATA,H.PLAN]
    for group in W.GROUPS[:3]:
        files += [group.PLAN,group.DATA,group.ROOT/'summary.json']
    _write(PLAN,dict(pins=W.T.G.B.A.pins(files),seed=SEED,scales=SCALES,start=START,
        method='Use the best learned-map rise on the 133 earlier approaches. '
        'Practice each of the 133 around a shared camera policy with eight '
        'paired variations plus center per approach. Give priority to success, '
        'then landing error or proximity to contact. Fit ten simultaneous joint '
        'stroke residuals by regularized least squares after each practice block. '
        'No action search in the direct motor. Evaluate final motor on later '
        '142 approaches, against the initial movement, global adjustment, and '
        'permuted assignment of the same motor residuals to camera keys. '
        'Also score replacing rise 40 only and adding as an extra example '
        'to the TT2044 selector. Archive development only.',
        gate='Require 8 more direct awards on 142 than initial and beat both '
        'permuted and global adjustment. Separately require 3 more choices '
        'paid than existing and at least tied frozen to continue as a selector.'))


def kernel(a,b):
    return np.exp(-np.square(a[:,None]-b).sum(2)/18.)


def fit(x,z):
    base = z.mean(0)
    coef = np.linalg.solve(kernel(x,x)+.35*np.eye(len(x)),z-base)
    return dict(x=x,base=base,coef=coef)


def infer(q,data):
    return data['base']+kernel(np.atleast_2d(q),data['x'])@data['coef']


def get_base():
    with np.load(G.R.BANK) as f:
        ix = np.where(f['learned'])[0]
        k = ix[np.argmax(f['y'][:,27+ix].sum(0))]
        assert k+27==START
        return f['x'],f['rise'][k],f['y'][:,START]


def setup(slot):
    P.S.C.worker([slot])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    return a,m,sim


def worker(slot,pipe):
    a,m,sim = setup(slot)
    _,_,optics,_ = F.E.bank()
    data = []
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(v for g in W.GROUPS[:3] for v in g.load(m,0)):
            if i%4!=slot:
                continue
            t = w['ticks'][0]
            pose,eta = K.predict(t['x'],optics)
            data.append((c,latch,t['ref'],pose,eta,W.key([t],None,0)))
        pipe.send(np.stack([d[-1] for d in data]))
        while (batch:=pipe.recv()) is not None:
            out = []
            for (c,latch,ref,q,eta,_),z in zip(data,batch,strict=True):
                u = T.motion(ref,m.limits,q,eta,z)
                s = D.score(a,sim,c,latch,u)
                out.append([s['legal'],T.C.F.B.cost(s),s['approach'][:,18]])
            pipe.send(np.asarray(out))


def update(center,noise,obs):
    legal,cost,_ = obs.transpose(1,0,2)
    # Tied awards are resolved by landing quality. If all failed, use the
    # nearest failures. Keep the previous center at full weight when legal.
    score = np.where(legal,np.minimum(cost,-1.),np.maximum(cost,0.))
    idx = np.argsort(score,axis=1,kind='stable')[:,:5]
    selected = np.take_along_axis(noise,idx[:,:,None],axis=1)
    paid = np.take_along_axis(legal,idx,axis=1)
    weight = np.where(paid,1.,np.where(paid.any(1,keepdims=True),0.,.55))
    weight[:,0] *= 2
    shift = (selected*weight[:,:,None]).sum(1)/weight.sum(1,keepdims=True)
    return center+shift*np.where(legal[:,:1],.45,1.)


def run():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    x,z0,y0 = get_base()
    ctx = mp.get_context('fork')
    pipes,jobs = [],[]
    for slot in range(4):
        parent,child = ctx.Pipe()
        job = ctx.Process(target=worker,args=(slot,child))
        job.start()
        child.close()
        pipes.append(parent)
        jobs.append(job)
    start = monotonic()
    try:
        for i,p in enumerate(pipes):
            np.testing.assert_array_equal(p.recv(),x[i::4])
        def measure(z):
            for i,p in enumerate(pipes):
                p.send(z[i::4])
            obs = np.empty((len(x),3,z.shape[1]))
            for i,p in enumerate(pipes):
                obs[i::4] = p.recv()
            return obs
        rng = np.random.default_rng(SEED)
        center = np.broadcast_to(z0,(N,len(z0))).copy()
        records = []
        for i,scale in enumerate(SCALES):
            delta = rng.normal(0,scale,(N,8,10))
            noise = np.concatenate((np.zeros((N,1,10)),delta,-delta),axis=1)
            obs = measure(center[:,None]+noise)
            if not i:
                np.testing.assert_array_equal(obs[:,0,0],y0)
            target = update(center,noise,obs)
            motor = fit(x,target)
            center = infer(x,motor)
            records.append(obs)
            print(i,obs[:,0,0].sum(),obs[:,0].any(1).sum(),round(monotonic()-start,1),flush=True)
        # Final center reissued afresh for the paired practice table.
        final = measure(center[:,None])
        print('final',final[:,0,0].sum(),flush=True)
        np.savez_compressed(DATA,**motor,records=records,final=final,target=target)
        _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),data=_hash(DATA),
            wins=[int(v[:,0,0].sum()) for v in records+[final]]))
    finally:
        for p,job in zip(pipes,jobs):
            if job.is_alive():
                try:
                    p.send(None)
                except BrokenPipeError:
                    pass
            p.close()
            job.join(10)
            if job.is_alive():
                job.terminate()


if __name__=='__main__':
    globals()[sys.argv[1]]()
