"""CL1780. Hindsight timing and height opportunity on weak drops."""
from pathlib import Path

import numpy as np

from . import landing_gain as exp, landing_play as trial
from .landing_gain import common, pair, fit, cpu, src
from .paired_departure import old

ROOT = Path('artifacts/cl1780_flight_floor')
KNOTS = np.arange(0,19,3)
PHASES = [0,-6,6]


def films(files):
    for e,state,tape,panel,_ in exp.cases(files,False):
        yield e,state,tape,panel
    for start in range(0,24,4):
        path = trial.ROOT/f'check-{start}.json.gz'
        files.append(path)
        block = pair.read(path)
        assert src.pins(list(map(Path,block['pins'])))==block['pins']
        for item in block['rows']:
            i = item['seed']-trial.FIRST
            path = trial.ROOT/f'prior-{i}.json.gz'
            files.append(path)
            r, = pair.read(path)
            f = item['prior']['film']
            e = pair.example(i,r,np.array(f['params']))
            yield e,old.audit.initial(r)['table'],f['tape'],1774


def height(h,deadline):
    event = h[...,1:,:]
    valid = (event[...,3]>0)&(event[...,3]<deadline)
    mm = np.where(valid,event[...,1]*1000,0.)
    low = np.minimum.accumulate(mm,axis=-1)
    power = ((mm>=45)&(event[...,0]>.05)).cumprod(-1).sum(-1)
    return low,power


def objective(low,power):
    m = low[...,:3]
    v = (.65*np.minimum(m/45,1.15)+.42*(m>=45)).sum(-1)+.33*power
    return .25*v[0]+.25*v.mean(0)+.50*v.min(0)


def stats(sim,e,p,u,q,phases):
    common.validate(e,u)
    h = np.stack([sim(fit.timing.desynchronize(p,j),u,e['setup']) for j in phases])
    low,power = height(h,e['deadline'])
    if e['frames']:
        cost,turn,issue,tail = common.base.motion.motion(e,q,u)
    else:
        cost,turn,issue,tail = np.zeros((4,len(u)))
    quiet = (turn<=turn[0])&(issue<=issue[0])&(tail<=tail[0]+.2)
    return dict(heights=(low>=45).sum(-1),power=power,high=(low>=50).sum(-1),
                low=low[...,:3],hits=h[0,:,:4],turn=turn,issue=issue,tail=tail,
                cost=cost,quiet=quiet,score=objective(low,power)-.16*(cost-cost[0]))


def changes(x,n,w):
    a = np.repeat(x[None],len(w),axis=0)
    b = np.exp(-.5*((np.arange(len(x)-n)[:,None]-KNOTS)/1.58)**2)
    a[:,n:,2::11] += (b/np.maximum(1.,b.sum(1,keepdims=True)))@w
    return a


def select(sim,play,e,state,tape):
    p, = e['p']
    x = fit.baseline(e)
    menus = [x]
    cues = pair.room.cues(e['frames'])
    for n in cues:
        shape = (len(KNOTS),3)
        rng = np.random.default_rng(178000+e['r']['seed'])
        mean = best = smooth = np.zeros(shape)
        sigma = np.full(shape,8.)
        if n<len(x):
            for _ in range(8):
                noise = rng.normal(size=(24,*shape))+.75*rng.normal(size=(24,len(KNOTS),1))
                w = np.concatenate(([np.zeros(shape),best,smooth],mean+sigma*noise,mean-sigma*noise)).clip(-24,24)
                u,q = play(p,e,changes(x,n,w),np.repeat(state[None],len(w),axis=0))
                np.testing.assert_array_equal(u[0],tape)
                assert np.all(u[:,:(e['r']['start']+n)]==u[0,:(e['r']['start']+n)])
                d = stats(sim,e,p,u,q,PHASES)
                order = np.argsort(-d['score'],kind='stable')
                best = w[order[0]]
                smooth = w[order[d['quiet'][order]][0]]
                elite = w[order[:7]]
                mean = .15*mean+.85*elite.mean(0)
                sigma = np.maximum(.45,.30*sigma+.70*elite.std(0))
        menus.extend(changes(x,n,np.stack([best,smooth])))
    u,q = play(p,e,np.stack(menus),np.repeat(state[None],len(menus),axis=0))
    np.testing.assert_array_equal(u[0],tape)
    d = stats(sim,e,p,u,q,[0,*range(-6,0),*range(1,7)])
    assert np.all(d['quiet'][::2])
    return dict(seed=e['r']['seed'],start=e['r']['start'],cues=cues,expiry=e['deadline'],
                pitch=u[:,:,1:4],**d)


def inputs():
    return [*exp.inputs(),Path(trial.__file__),Path(pair.room.__file__),Path(__file__),ROOT/'PROTOCOL.md']


def main():
    files = inputs()
    rows = []
    with pair.runtime() as (play,sim):
        for e,state,tape,panel in films(files):
            p, = e['p']
            if abs(p[109]-.62)>1.e-8:
                continue
            r = select(sim,play,e,state,tape)
            rows.append(dict(panel=panel,**r))
            print(len(rows),panel,r['seed'],r['heights'].min(0),np.round(r['low'][:,:,1].min(0)),cpu(),flush=True)
    common.write(ROOT,dict(rows=rows),files)


if __name__=='__main__':
    main()
