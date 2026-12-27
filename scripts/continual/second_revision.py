"""CL1767. Use a new flight's public return estimate to learn ongoing joint rates."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import strike_revision as previous, lift_archive as archive
from .strike_revision import base, study

ROOT = Path('artifacts/cl1767_second_revision')
FIT = ROOT/'fit.json'
TIMES = np.array([5.,2.,-1.,-4.,-7.,-10.])
DIM = (len(TIMES),7)
cpu = previous.capture.score.past.job.base.cpu


def cue(frames):
    for j, t in enumerate(frames):
        effect = t['effect']
        if effect['n'] == 2 and effect['request']:
            r = effect['request']
            return dict(at=j, h=(r['time']-t['obs']['now']-.5)*30, speed=-r['incoming'])
    return None


def terms(z, length, fixed=None):
    out = np.zeros((length,len(TIMES)))
    if z is not None:
        k = z['at']
        h = (z['h'] if fixed is None else fixed)-np.arange(length-k)
        weight = np.exp(-.5*((h[:,None]-TIMES)/1.6)**2)
        out[k:] = weight/np.maximum(1.,weight.sum(1,keepdims=True))
    return out


def rates(x, z, w, fixed=None):
    a = np.repeat(x[None],len(w),axis=0)
    if z is not None:
        t = terms(z,len(x),fixed)
        v = t@w
        request = v[:,:,:3]+v[:,:,3:4]*np.clip((z['speed']-1.4)/.4,-1.5,1.5)
        a[:,:,2::11] += np.clip(request,-6.,6.)
        a[:,:,3::11] += v[:,:,4:5]
        a[:,:,5::11] += v[:,:,5:6]
        a[:,:,7::11] += v[:,:,6:7]
    return a


def cases(files, training):
    for i,(e, data, old) in enumerate(previous.episodes(files)):
        if training and i>=72:
            return
        if not training and i<72:
            continue
        initial = base.run.start(1)[0]
        initial[:24] = data['initial'][0]
        yield e,base.fit.baseline(e),cue(e['frames']),initial,old


def value(play, sim, sample, w):
    gains, powers = [],[]
    for e,x,z,initial,old in sample:
        p, = e['p']
        batch = rates(x,z,w)
        u,q = play(p,e,batch,np.repeat(initial[None],len(w),axis=0))
        previous.validate(e,u)
        np.testing.assert_array_equal(u[0,:,1:4],old['active']['pitch'][0])
        n, high = archive.grades(base,sim,p,e,u,(-6,0,6))
        motion = base.motion.motion(e,q,u)[0]
        v = n+high*.8+.35*(n>=2)+.5*(n>=3)
        score = .3*v[1]+.35*v.mean(0)+.35*v.min(0)
        delta = score-score[0]
        gains.append(delta+1.1*delta.clip(max=0)-.6*(motion-motion[0]))
        powers.append(n[1])
    return np.mean(gains,axis=0)-.002*(w*w).mean(axis=(1,2)),np.sum(powers,axis=0)


def fit():
    files = [*previous.inputs(), ROOT/'PROTOCOL.md', Path(__file__), Path(archive.__file__)]
    examples = list(cases(files,True))
    sample = [r for r in examples if r[2] is not None]
    rng = np.random.default_rng(176700)
    mean, best = np.zeros(DIM),np.zeros(DIM)
    sigma = np.full(DIM,1.5)
    log = []
    with base.fit.runtime() as (play,sim):
        for phase in range(16):
            noise = rng.normal(size=(32,*DIM))*sigma
            noise[:,:,:3] += rng.normal(size=(32,len(TIMES),1))*sigma[None,:,:1]
            batch = np.concatenate(([np.zeros(DIM),best,mean],mean+noise,mean-noise)).clip(-5.,5.)
            score,powers = value(play,sim,sample,batch)
            rank = np.argsort(-score,kind='stable')
            elite = batch[rank[:9]]
            best = batch[rank[0]]
            mean = .3*mean+.7*elite.mean(0)
            sigma = np.maximum(.12,.6*sigma+.4*elite.std(0))
            log.append(dict(round=phase+1,score=float(score.max()),powers=int(powers[rank[0]]),
                            base=int(powers[0]),cpu=cpu()))
            print(log[-1],flush=True)
            if cpu()>90:
                break
    with FIT.open('x') as f:
        json.dump(dict(n=len(examples),eligible=len(sample),gain=best.tolist(),
                       lead=float(np.mean([r[2]['h'] for r in sample])),
                       log=log,pins=base.src.pins(files),cpu=cpu()),f,allow_nan=False)
        f.write('\n')


def test():
    fit = json.loads(FIT.read_bytes())
    assert base.src.pins(list(map(Path,fit['pins']))) == fit['pins']
    files = [*map(Path,fit['pins']),FIT]
    gain = np.asarray(fit['gain'])
    rows = []
    with base.fit.runtime() as (play,sim):
        for e,x,z,state,old in cases(files,False):
            p, = e['p']
            a = rates(x,z,np.stack([np.zeros_like(gain),gain]))
            fixed = rates(x,z,gain[None],fit['lead'])
            u0,q0 = play(p,e,np.vstack([a,fixed]),np.repeat(state[None],3,axis=0))
            u1,q1 = play(p,e,a,np.repeat(state[None],2,axis=0),learning='fixed')
            u,q = np.vstack([u0,u1]),np.vstack([q0,q1])
            np.testing.assert_array_equal(u[0,:,1:4],old['active']['pitch'][0])
            np.testing.assert_array_equal(u[3,:,1:4],old['fixed']['pitch'][0])
            previous.validate(e,u)
            k = e['r']['start']
            at = k+z['at'] if z is not None else len(u[0])
            first = [next((j-at for j,c in enumerate(row)
                           if not np.array_equal(c,u[3*(i>=3),j])),None) for i,row in enumerate(u)]
            assert all(d is None or d>=0 for d in first)
            n, high = previous.grade(sim,e,u)
            if k is not None:
                turns,issued,tail = base.motion.motion(e,q,u)[1:]
            else:
                turns,issued,tail = [np.zeros(len(u),int)]*3
            rows.append(dict(seed=old['seed'],panel=old['panel'],cue=z,offer=e['r']['offer'],
                             group=e['r']['group'],pitch=u[:,:,1:4].astype(int), first=first,
                             turns=turns,issued=issued,tail=tail,phases=n,high_phases=high,hits=n[6],
                             high=high[6],floor=n.min(0),strong=high.min(0)))
    n = np.stack([r['hits'] for r in rows])
    stats = dict(n=len(rows),eligible=sum(r['cue'] is not None for r in rows),
                 changed=np.sum([[i is not None for i in r['first']] for r in rows],axis=0),
                 opening=(n>0).sum(0),pairs=(n>1).sum(0),triples=(n>2).sum(0),
                 peak=np.max([r['tail'] for r in rows],axis=0),
                 **{k:np.sum([r[k] for r in rows],axis=0)
                    for k in ('hits','high','floor','strong','turns','issued')})
    previous.write(ROOT,dict(rows=rows,stats=stats,
                   actors=['base','learned','mean','base_fixed','learned_fixed']),files)


if __name__=='__main__':
    dict(fit=fit,test=test)[sys.argv[1]]()
