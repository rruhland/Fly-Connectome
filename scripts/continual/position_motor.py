"""CL1583. Learned position readout with damped, bounded discrete tracking."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import rise_motor as prev
from .rise_motor import src, ref, law, fork, brake

ROOT = Path('artifacts/cl1583_position_motor')
OFFSETS = np.array([0.,-.12,.12])  # ±4 ms at 30 Hz
CENTERS = np.arange(6.,-25.,-2.)
N = 7
WIDTH = len(CENTERS)*N


def basis(h):
    x = np.exp(-.5*((np.clip(h,-26.,8.)[...,None]-CENTERS)/1.55)**2)
    return x/x.sum(axis=-1,keepdims=True)


def features(ratio,speed,body,origin,start):
    return np.column_stack(np.broadcast_arrays(
        1.,np.clip((ratio-.70)/.15,-1.5,1.5), np.clip((speed-2.1)/.35,-1.5,1.5),
        np.clip((np.array(body)-.45)/.32,-1.5,1.5),origin/14.,start/24.,[-1.,0.,1.]))


def episode(r,z,panel,screen):
    tr = z['trace'][16:]
    a = np.array(r['tape'] if screen else r['commands'][0],float)
    assert r['seed']==z['seed']
    np.testing.assert_array_equal(a,np.array([t['issued'] for t in tr])/ref.STEP)
    stop = r['stop']
    cut = next((i for i,t in enumerate(tr[:stop]) if t['choice'] and t['effect']['n']==1
                and t['effect']['request'] and t['effect']['ratio'] is not None),stop)
    o = a[0,1:4]
    ex = dict(r=r,panel=panel,screen=screen,tape=a,origin=o,cut=cut,stop=stop,
              deadline=(r['params'][107]+stop)/30)
    if cut<stop:
        assert cut>=2
        first = tr[cut]
        c,m = first['choice'],first['opening']
        h = c['originalH']-np.arange(stop-cut)
        np.testing.assert_allclose(h,[t['choice']['originalH'] for t in tr[cut:stop]],rtol=0,atol=1.e-9)
        speed = m['rise']/m['ratio']
        x = features(c['ratio'],speed,c['body'],o,a[cut-1,1:4]-o)
        ex.update(x=x,h=h,phase=basis(h[None]+OFFSETS[:,None]),
                  observations=[dict(h=t['choice']['originalH'],body=t['choice']['body'],
                                     extended=t.get('renewed')) for t in tr[cut:stop]],
                  speed=speed,ratio=c['ratio'])
    return ex


def dataset(files,screen):
    for name,batch,p in prev.batches(files,screen):
        files.append(p)
        for r,z in zip(batch,json.loads(gzip.decompress(p.read_bytes()))[:-1],strict=True):
            yield episode(r,z,name,screen)


def initialize(data):
    design,labels = [],[]
    for e in data:
        if 'x' not in e:
            continue
        u = e['tape'][e['cut']-2:e['stop'],1:4]-e['origin']
        v = np.diff(u,axis=0)
        design.append(np.einsum('tj,ik->tijk',e['phase'][0],e['x']).reshape(-1,WIDTH))
        labels.append((u[1:-1]+(v[1:]-.35*v[:-1])/.65).ravel())
    a,y = np.concatenate(design),np.concatenate(labels)
    return np.linalg.solve(a.T@a+np.eye(WIDTH)*1.5,a.T@y)


def step(target,u,v,origin,limit):
    desired = np.floor(.65*(target-u)+.35*v+.5)
    rate = np.minimum(np.maximum(desired,np.maximum(-8,v-limit)),np.minimum(8,v+limit))
    return brake.safe(rate,u,origin)


def issue(ex,w,custom=None):
    """Batch weights × clock × time × joint. The pitch head sees no later optical marks."""
    w = np.asarray(w).reshape(-1,len(CENTERS),N)
    out = np.broadcast_to(ex['tape'],(len(w),3,*ex['tape'].shape)).copy()
    if 'x' not in ex:
        return out
    k,end,o = ex['cut'],ex['stop'],ex['origin']
    x = ex['x'] if custom is None else custom
    target = np.matmul(ex['phase'][None],(w@x.T)[:,None])
    u = out[:,:,k-1,1:4]-o
    v = u-(out[:,:,k-2,1:4]-o)
    for j,h in enumerate(ex['h']):
        # Acceleration authority tightens as the nominal transition is reached.
        limit = 4 if h<=0 else 7
        v = step(target[:,:,j],u,v,o,limit)
        u = u+v
        out[:,:,k+j,1:4] = u+o
    out[:,:,end:,1:4] = out[:,:,end-1:end,1:4]
    return out


def evaluate(sim,ex,tapes):
    a = tapes.reshape(-1,*tapes.shape[-2:])
    y = prev.evaluate(sim,ex,a)
    return y.reshape(*tapes.shape[:-2],*y.shape[-2:])


def reward(ex,tapes,hits):
    k,end = ex['cut'],ex['stop']
    n = prev.count(hits.reshape(-1,*hits.shape[-2:]),ex['deadline']).reshape(hits.shape[:-2])
    v,z,d,t = np.moveaxis(hits[:,:,1:4,:4],-1,0)
    room = (t>0)*(t<ex['deadline'])*(.5+np.clip((z-.045)/.045,-1.,1.)+
             .32*np.clip(v/.18,-1.,1.)-.66*(d/.076)**2)
    margin = .7*room[:,:,0]+(n>0)*room[:,:,1]+.6*(n>1)*room[:,:,2]
    a = np.diff(tapes[:,:,k-2:end,1:4],n=2,axis=2)
    loss = np.maximum(0,ex['base']-n)
    score = 2.4*n+1.1*(n>=2)+margin-1.5*loss-.05*np.mean(a*a,axis=(2,3))
    return .55*score.mean(1)+.45*score.min(1),n


def check(sim,e):
    tape = e['tape']
    y = evaluate(sim,e,tape[None])[0]
    r = e['r']
    expected = r['expected'] if e['screen'] else r['checks'][0]
    np.testing.assert_allclose(y[y[:,3]>0,:5],np.array(expected).reshape(-1,5),rtol=0,atol=1.e-7)
    e['base'] = int(prev.count(y[None],e['deadline'])[0])


def train(sim,data):
    rng = np.random.default_rng(158300)
    init = initialize(data)
    center,best = init.copy(),init.copy()
    size = np.full(WIDTH,3.)
    log = []
    for epoch in range(45):
        delta = rng.standard_normal((17,WIDTH))*size
        w = np.vstack([best,center,center+delta,center-delta])
        results = [reward(e,a,evaluate(sim,e,a)) for e in data if 'x' in e for a in [issue(e,w)]]
        score = np.mean([p for p,_ in results],axis=0)
        elite = np.argsort(-score,kind='stable')[:7]
        center = .25*center+.75*w[elite].mean(0)
        size = np.maximum(.35,.65*size+.35*w[elite].std(0))
        if epoch%7==6:
            size = np.maximum(size,1.25)
        best = w[elite[0]].copy()
        n = np.stack([u for _,u in results])
        log.append(dict(epoch=epoch,total=n.sum(0)[elite[0]].tolist(),floor=int(n.min(2).sum(0)[elite[0]]),
                        score=float(score.max()),cpu=ref.job.cpu()))
        if epoch%5==0:
            print(log[-1],flush=True)
    return dict(imitate=init.tolist(),learned=best.tolist(),progress=log)


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),*prev.sources()]
    data = list(dataset(files,False))
    assert len(data)==56
    with law.runtime(fork) as sim:
        for e in data:
            check(sim,e)
        print('practice',sum(e['base'] for e in data),flush=True)
        fit = train(sim,data)
    fit.update(pins=src.pins(files),cpu=ref.job.cpu())
    with (ROOT/'fit.json').open('x') as out:
        json.dump(fit,out,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    main()
