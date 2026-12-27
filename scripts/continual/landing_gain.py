"""CL1772. Learn a direct response to mean landing error over paired releases."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import paired_departure_score as pair
from .paired_departure_score import fit, common, cpu, src

ROOT = Path('artifacts/cl1772_landing_gain')
KNOTS = np.array([8.,4.,1.,-2.])
SHAPE = (4,3,5)
MODES = ('center','score')


def projection(frames):
    out = np.zeros(len(frames))
    last = None
    for j,t in enumerate(frames):
        for m in t['obs']['samples']:
            if not m:
                continue
            if last and m['t']>last['t'] and m['vz']>0:
                y = m['y']+.250*(m['y']-last['y'])/(m['t']-last['t'])
                out[j:] = np.clip(y/.065,-1.5,1.5)
                return out
            last = m
    return out


def basis(e):
    h = np.array([t['choice']['originalH'] for t in e['frames']])
    v = np.exp(-.5*((h[:,None]-KNOTS)/1.85)**2)
    return v/np.maximum(1.,v.sum(1,keepdims=True))


def apply(e,x,b,z,w,scale=1.):
    # Last two terms are evaluated by the ordinary controller on its own history.
    a = np.repeat(x[None],len(w),axis=0)
    if len(x):
        y = (b@w.reshape(len(w),4,15)).reshape(len(w),len(x),3,5)
        delta = y[:,:,:,0]+y[:,:,:,1]*(np.mean(e['origin'])/14.)
        delta += y[:,:,:,2]*z[None,:,None]*np.asarray(scale).reshape(-1,1,1)
        a[:,:,2::11] += delta.clip(-14.,14.)
        a[:,:,3::11] += y[:,:,:,3]
        a[:,:,5::11] += y[:,:,:,4]
    return a


def cases(files,practice):
    if practice:
        for k in range(0,16,4):
            path = pair.ROOT/f'check-{k}.json.gz'
            files.append(path)
            block = pair.read(path)
            assert src.pins(list(map(Path,block['pins'])))==block['pins']
            for c in block['cases']:
                for item in c['rows']:
                    f = item['film']
                    p = np.array(f['params'])
                    file = pair.ROOT/item['sign']/f"prior-{c['index']}.json.gz"
                    files.append(file)
                    r, = pair.read(file)
                    state = pair.old.audit.initial(r)['table']
                    e = pair.example(c['index'],r,p)
                    yield e,state,f['tape'],1771,None
    for i,(e,read,old) in enumerate(common.episodes(files)):
        if practice and i>=72:
            break
        if not practice and i<72:
            continue
        state = pair.run.start(1)[0]
        state[:24] = read['initial'][0]
        tape = np.array(e['tape'])
        tape[:,1:4] = old['active']['pitch'][0]
        yield e,state,tape,old['panel'],old


def practice_samples(files):
    out = []
    for e,state,tape,panel,_ in cases(files,True):
        if panel!=1771 and not e['frames']:
            continue
        out.append((e,state,tape,fit.baseline(e),basis(e),projection(e['frames'])))
    return out


def value(sample,w,play,sim,center):
    changes,offset,powers = [],[],[]
    for j,(e,state,tape,x,b,z) in enumerate(sample):
        p, = e['p']
        u,q = play(p,e,apply(e,x,b,z,w),np.repeat(state[None],len(w),axis=0))
        np.testing.assert_array_equal(u[0],tape)
        common.validate(e,u)
        if not e['frames']:
            assert j<32
            offset.append(np.full(len(w),np.nan))
            continue
        h = np.stack([sim(fit.timing.desynchronize(p,k),u,e['setup']) for k in (0,-6,6)])
        if j<32:
            # Entry 2 is the crossing after the first eligible power.
            offset.append(np.where(h[0,:,2,2]>0,h[0,:,2,5],np.nan))
        n,high = [np.stack([pair.run.fit.prev.count(a,e['deadline'],mm) for a in h]) for mm in (45,50)]
        powers.append(n[0])
        score = .55*n+.45*high+.4*(n>=1)+.25*(n>=2)+.4*(n>=3)
        y = .35*score[0]+.25*score.mean(0)+.40*score.min(0)
        d = y-y[0]
        cost = common.base.motion.motion(e,q,u)[0]
        v = d+.62*np.minimum(0.,d)-.32*(cost-cost[0])
        changes.append(v*(2.25 if j<32 else 1.))
    pair_y = np.stack(offset).reshape(16,2,len(w))
    x = np.abs(pair_y.mean(1))/.076
    valid = np.isfinite(x[:,0])
    loss = np.minimum(2.,np.where(np.isfinite(x),x,2.))[valid].mean(0)
    score = np.mean(changes,axis=0)-.00010*(w*w).mean(axis=(1,2,3))
    if center:
        score -= .42*(loss-loss[0])
    return score,np.sum(powers,axis=0),loss


def inputs():
    return [*common.inputs(),*pair.study.inputs(),Path(pair.__file__),Path(__file__),
            ROOT/'PROTOCOL.md',Path(fit.law.__file__)]


def learn(mode):
    files = inputs()
    sample = practice_samples(files)
    rng = np.random.default_rng(177200)
    best = np.zeros(SHAPE)
    mean = best.copy()
    sigma = np.broadcast_to([3.8,1.8,3.2,1.8,1.4],SHAPE)
    log = []
    with pair.runtime() as (play,sim):
        for k in range(24):
            noise = rng.normal(size=(32,*SHAPE))
            noise += .6*rng.normal(size=(32,4,1,5))
            batch = np.concatenate(([np.zeros(SHAPE),best,mean],mean+sigma*noise,mean-sigma*noise)).clip(-12.,12.)
            scores,n,loss = value(sample,batch,play,sim,mode=='center')
            rank = np.argsort(-scores,kind='stable')
            elite = batch[rank[:9]]
            j = rank[0]
            best = batch[j]
            mean = .35*mean+.65*elite.mean(0)
            sigma = np.maximum(.12,.48*sigma+.52*elite.std(0))
            log.append(dict(round=k+1,score=float(scores[j]),count=int(n[j]),base=int(n[0]),
                            center=float(loss[j]),reference=float(loss[0]),cpu=cpu()))
            print(log[-1],flush=True)
            if cpu()>130:
                break
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(dict(mode=mode,w=best.tolist(),log=log,pins=src.pins(files),cpu=cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in MODES
    learn(mode)
