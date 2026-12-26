"""CL1600. Practice an entire pitch motion including the first voluntary movement."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import position_motor as fit
from .position_motor import src, prev, ref, fork, law, brake

ROOT = Path('artifacts/cl1600_monotone_drive')
CENTERS = np.arange(10.,-25.,-2.)
WIDTH = 8*len(CENTERS)
MODES = ('rise','free')
SIGNS = (0,1,-1)


def input_vector(h, speed, body, ratio, origin, revised):
    basis = np.exp(-.5*((np.clip(h,-25.,11.)-CENTERS)/1.55)**2)
    basis /= basis.sum()
    x = np.column_stack(np.broadcast_arrays(1.,np.clip((speed-2.1)/.35,-1.5,1.5),
         np.clip((np.array(body)-.45)/.32,-1.5,1.5),np.clip((ratio-.65)/.15,-1.5,1.5),
         np.array(origin)/14.,[-1.,0.,1.],[1.,0.,1.],float(revised)))
    return (basis[None,:,None]*x[:,None,:]).reshape(3,-1)


def feature(t,origin):
    c,o = t['choice'],t['opening']
    return input_vector(c['originalH'],o['rise']/o['ratio'],c['body'],c['ratio'],origin,
                        c['ratio']!=.55)


def dataset(files,screen):
    for n,batch,path in prev.batches(files,screen):
        files.append(path)
        z = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        for r,record in zip(batch,z,strict=True):
            e = fit.episode(r,record,n,screen)
            k,end = r['start'],r['stop']
            if k is not None:
                frames = record['trace'][16+k:16+end]
                e['design'] = np.stack([feature(t,e['origin']) for t in frames])
                e['limit'] = np.array([7 if t['choice']['period'] is None else 4 for t in frames])
                assert k>=2 and len(frames)==end-k
            yield e


def initial(rows):
    targets,mat = [],[]
    for e in rows:
        k,end = e['r']['start'],e['stop']
        if k is None:
            continue
        pos = e['tape'][k-2:end,1:4]-e['origin']
        v = np.diff(pos,axis=0)
        targets.append((v[1:]-.32*v[:-1]+.10*pos[1:-1]).ravel())
        mat.append(e['design'].reshape(-1,WIDTH))
    x,y = np.concatenate(mat),np.concatenate(targets)
    return np.linalg.solve(x.T@x+1.5*np.eye(WIDTH),x.T@y)


def advance(raw,u,v,o,limit,rise):
    d = np.floor(raw+.32*v-.10*u+.5)
    d = np.minimum(np.maximum(d,np.maximum(-8,v-limit)),np.minimum(8,v+limit))
    if rise and limit==7:
        d = np.minimum(0,d)
    return brake.safe(d,u,o)


def issue(e,w,rise):
    tape = np.broadcast_to(e['tape'],(len(w),*e['tape'].shape)).copy()
    k,end,o = e['r']['start'],e['stop'],e['origin']
    if k is None:
        return tape
    u = v = np.zeros((len(w),3))
    values = e['design']@w.T
    for j,(x,d) in enumerate(zip(values,e['limit']),k):
        v = advance(x.T,u,v,o,d,rise)
        u = u+v
        tape[:,j,1:4] = u+o
    tape[:,end:,1:4] = (u+o)[:,None]
    return tape


def stress(sim,e,tape):
    p = np.array(e['r']['params'],float)
    setting = law.calibration(e['panel'] if e['screen'] else 'constant',p[109],2.,0.)
    ys = []
    for sign in SIGNS:
        p[106] = sign
        ys.append(sim(p,tape,setting))
    return np.stack(ys,axis=1)


def count(e,ys):
    return prev.count(ys.reshape(-1,*ys.shape[-2:]),e['deadline']).reshape(ys.shape[:2])


def fitness(e,tape,ys):
    n = count(e,ys)
    v,z,d,t = np.moveaxis(ys[:,:,1:4,:4],-1,0)
    margin = (t>0)*(t<e['deadline'])*(.5+.95*np.clip((z-.045)/.045,-1.,1.)+
             .32*np.clip(v/.18,-1.,1.)-.66*(d/.076)**2)
    reach = .7*margin[:,:,0]+(n>0)*margin[:,:,1]+.6*(n>1)*margin[:,:,2]
    a = np.diff(tape[:,e['r']['start']-2:e['stop'],1:4],n=2,axis=1)
    score = 2.4*n+1.1*(n>=2)+reach-1.4*np.maximum(0,e['baseline']-n)
    return .55*score.mean(1)+.45*score.min(1)-.06*np.mean(a*a,axis=(1,2)),n


def train(sim,rows,w0,mode):
    rng = np.random.default_rng(160000)
    center = best = w0.copy()
    std = np.full(WIDTH,1.75)
    history = []
    for i in range(40):
        noise = rng.standard_normal((16,WIDTH))*std
        w = np.vstack([best,center,center+noise,center-noise])
        pairs = [fitness(e,a,stress(sim,e,a)) for e in rows if 'design' in e
                 for a in [issue(e,w,mode=='rise')]]
        score = np.mean([y for y,n in pairs],axis=0)
        n = np.stack([n for y,n in pairs])
        elite = np.argsort(-score,kind='stable')[:7]
        center = .25*center+.75*w[elite].mean(0)
        std = np.maximum(.16,.64*std+.36*w[elite].std(0))
        if i%10==9:
            std = np.maximum(std,.62)
        best = w[elite[0]].copy()
        history.append(dict(epoch=i,hits=n.sum(0)[elite[0]].tolist(),score=float(score.max()),
                     floor=int(n.min(2).sum(0)[elite[0]]),cpu=ref.job.cpu()))
        if i%5==0:
            print(mode,history[-1],flush=True)
    return dict(w=best.tolist(),progress=history)


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(fit.__file__),*prev.sources()]
    data = list(dataset(files,False))
    assert len(data)==56
    w0 = initial(data)
    with law.runtime(fork) as sim:
        for e in data:
            fit.check(sim,e)
            e['baseline'] = count(e,stress(sim,e,e['tape'][None]))[0]
        print('practice',sum(e['baseline'] for e in data),flush=True)
        models = {m:train(sim,data,w0,m) for m in MODES}
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(initial=w0.tolist(),models=models,cpu=ref.job.cpu(),pins=src.pins(files)),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
