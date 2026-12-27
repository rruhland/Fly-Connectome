"""CL1692. Read learned rapid response as an input to later motor feedback."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from . import branch_rates as initial, late_credit as late
from .late_credit import fit,prior,film,ref,run,timing,src,motor,screen,comparison

ROOT = Path('artifacts/cl1692_response_drive')
CENTERS = [0.,-3.,-6.,-9.,-12.,-15.,-18.,-21.]
MODES = ('signed','size')
PANELS = ('switch','gentle','shared','replica')
N,STEPS = 80,12


def body(state):
    return state[:24].reshape(3,8)[:,:3].sum(1)


def read(b,prior):
    return float(np.clip(((b[0]-b[1])-(prior[0]-prior[1]))/.45,-1,1))


def gains(value,mode):
    if mode=='size':
        return np.array([abs(value)])
    if mode=='signed':
        return np.array([max(value,0),max(-value,0)])
    raise ValueError('Missing response mode')


def design(e):
    z = np.zeros((len(e['frames']),len(CENTERS)))
    if e['cut']<e['stop'] and e['ratio']>.71:
        h = np.array([t['choice']['originalH'] for t in e['frames']])
        use = (np.arange(len(z))>=e['cut']-e['r']['start'])&(h<=0.)
        z[use] = prior.basis(h[use],CENTERS)
    return z


def inputs(x,z,w):
    a = np.broadcast_to(x,(len(w),*x.shape)).copy()
    a[:,:,2::11] += (w@z.T)[:,:,None]
    return a


def streams(files):
    yield 'switch',initial.films.old.switch(files)
    yield 'gentle',initial.films.film.histories(files)
    for key in film.PANELS:
        yield key,film.histories(files,key)


def training(play,files):
    origin = body(run.start(1)[0])
    batch = []
    for panel,histories in streams(files):
        for history in histories:
            states = run.start(2)
            for e in history:
                x,z = fit.baseline(e),design(e)
                p = e['p'][0]
                alt = p.copy()
                alt[31:49] = np.r_[p[40:49],p[31:40]]
                for arm,p in enumerate((p,alt)):
                    state = states[arm:arm+1]
                    r = read(body(state[0]),origin)
                    if z.any() and r:
                        batch.append((e,p,x,z,state.copy(),r))
                    u,_ = play(p,e,x[None],state)
                    if not arm and panel in film.PANELS:
                        np.testing.assert_array_equal(e['tape'],u[0])
    return batch


def reward(play,sim,batch,params,mode):
    score = []
    for e,p,x,z,state,response in batch:
        w = gains(response,mode)@params
        u,q = play(p,e,inputs(x,z,w),np.repeat(state,len(w),axis=0))
        motor.check_commands(e,u)
        prefix = e['r']['start']+np.argmax(z.any(1))
        assert np.all(u[:,:prefix]==u[0,:prefix])
        v = []
        for t in (-6,0,6):
            y = sim(timing.desynchronize(p,t),u,e['setup'])
            v.append(late.score(e,y))
        v = np.array(v)-1.5*fit.motion(e,q)
        score.append(v-v[:,:1])
    a = np.array(score)
    return (.65*a.mean(1)+.35*a.min(1)).mean(0)-.001*np.mean(params**2,axis=(1,2))


def learn(mode):
    files = [Path(__file__),ROOT/'PROTOCOL.md',fit.FIT,Path(late.__file__),Path(fit.__file__),
             Path(prior.__file__),Path(timing.__file__),Path(motor.__file__),*run.sources()]
    rng = np.random.default_rng(169200)
    base = mean = best = np.zeros((len(gains(0.,mode)),len(CENTERS)))
    spread = np.full_like(base,4.)
    trace = []
    with fit.runtime() as (play,sim):
        batch = training(play,files)
        for j in range(STEPS):
            noise = spread*rng.normal(size=(N//2,*mean.shape))
            population = np.concatenate(([base,best,mean],mean+noise,mean-noise)).clip(-16,16)
            value = reward(play,sim,batch,population,mode)
            elite = np.argsort(-value,kind='stable')[:10]
            assert value[0]==0 and np.isfinite(value).all()
            best = population[elite[0]]
            trace.append(dict(value=float(value.max()),w=best.tolist(),mean=float(value[2])))
            mean = .2*mean+.8*population[elite].mean(0)
            spread = np.maximum(.22,.45*spread+.55*population[elite].std(0))
            print(mode,len(batch),j,value.max(),ref.job.cpu(),flush=True)
    out = dict(trace=trace,mode=mode,n=len(batch),weights=best.tolist(),pins=src.pins(files),
               centers=CENTERS,prior=body(run.start(1)[0]).tolist(),cpu=ref.job.cpu())
    with (ROOT/f'{mode}.json').open('x') as f:
        json.dump(out,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    learn(sys.argv[1])
