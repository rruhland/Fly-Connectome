"""CL1700. Diagnose steady delivery from prior movements, with no ball feedback."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import arrival_skill_alternative as cycle, arrival_skill_alternative_replay as replay
from . import response_shape as shape, paired_spin_drive_film as films
from .paired_spin_drive_film import fit, ref, run, src

ROOT = Path('artifacts/cl1700_learned_lift_capacity')
SOURCE = Path(__file__).with_name('fast_impact.cpp')
PHASES = (.25,.5,.75,.96)
WINDOW = .25
TIGHT = ('position','step','change')
NAMES = ('table','one','six','swap','informed',*TIGHT)


def observe(play,hist):
    bank = run.start(1)
    def kernel():
        return bank[0,:24].reshape(3,8).copy()
    models = {'table':kernel()}
    for j,e in enumerate(hist):
        u,_ = play(e['p'][0],e,fit.baseline(e)[None],bank)
        np.testing.assert_array_equal(u[0],e['tape'])
        if j==0:
            models['one'] = kernel()
    assert len(hist)==6
    models['six'] = kernel()
    models['swap'] = models['six'][[1,0,2]]
    return models


@lru_cache(None)
def transfer(n):
    # Basis responses to an arbitrary periodic sequence of center increments.
    basis = np.repeat(np.eye(n),len(cycle.END),axis=0)
    prior = json.loads(cycle.PREFIX.read_bytes())['rows']
    gains = [np.array(r['params'][128:138]).reshape(2,5) for r in prior if r['offer']==0]
    assert len(gains)==4
    return np.stack([basis+sum(cycle.flex(basis,m) for m in modes) for modes in gains])


def predict(w,n):
    # w[j,k] predicts the next measured increment from a k-step old request.
    d = np.eye(n)-np.roll(np.eye(n),1,axis=0)
    lever = shape.LEVER*run.STEP/1000
    rigid = np.hstack([30*l*sum(a*np.roll(d,i,axis=0) for i,a in enumerate(x))
                        for x,l in zip(w,lever,strict=True)])
    return transfer(n)@rigid


def indices(n,phase):
    t = (np.arange(n)[:,None]+cycle.END).ravel()
    return np.abs((t-phase+n/2)%n-n/2)<=WINDOW+1.e-8


def solve(speed,n,origin,policy):
    from scipy.optimize import linprog
    p = np.zeros(142)
    p[111:114] = origin
    matrix,b,limits = cycle.bounds(p,n)
    b = b.astype(float)
    if policy=='position':
        limits = [(.75*l,.75*h) for l,h in limits[:-1]]+limits[-1:]
    if policy=='step':
        b[:6*n] *= .75
    if policy=='change':
        b[6*n:] *= .75
    candidates = []
    for a in PHASES:
        v = speed[:,indices(n,a),:].reshape(-1,3*n)
        mat = np.vstack([np.column_stack([matrix,np.zeros(len(b))]),
                         np.column_stack([-v,np.ones(len(v))])])
        rhs = np.r_[b,np.zeros(len(v))]
        obj = np.r_[np.zeros(3*n),-1.]
        opt = linprog(obj,A_ub=mat,b_ub=rhs,bounds=limits,method='highs')
        if not opt.success:
            raise RuntimeError(opt.message)
        assert np.max(mat@opt.x-rhs)<1.e-6
        candidates.append(dict(phase=a,pitch=opt.x[:-1].reshape(3,n).tolist(),best=float(opt.x[-1])))
    return max(candidates,key=lambda r:r['best'])


def delivered(reader,p,record):
    pitch = np.array(record['pitch'])
    n = pitch.shape[1]
    use = indices(n,record['phase'])
    linear = float((cycle.delivery(p,n,'filtered')@pitch.ravel())[use].min())
    tape = np.tile(p[110:115],(1,100*n,1))
    tape[:,:,1:4] += np.tile(pitch.T,(100,1))
    assert abs(tape).max()<=34+1.e-7 and abs(tape-p[110:115]).max()<=34+1.e-7
    assert abs(np.diff(tape,axis=1)).max()<=8+1.e-7
    assert abs(np.diff(tape,n=2,axis=1)).max()<=4+1.e-7
    dt = np.tile(cycle.DURATION,n)
    def test(sign):
        h = p.copy()
        h[106] = sign
        face = reader(h,tape)[0,-len(dt)-1:,1]
        return float((np.diff(face)/dt)[use].min())
    z = [test(s) for s in (0.,-1.,1.)]
    return dict(linear=linear,quiet=z[0],minus=z[1],plus=z[2],stress=min(z))


def grade(reader,p,w):
    rows = []
    for n in cycle.PERIODS:
        exact = cycle.delivery(p,n,'filtered')[None]
        for mode in NAMES:
            speeds = predict(w[mode],n) if mode in w else exact
            v = solve(speeds,n,p[111:114],mode)
            v.update(delivered(reader,p,v))
            if mode not in w:
                assert abs(v['linear']-v['best'])<1.e-6
            rows.append(dict(mode=mode,n=n,need=cycle.required(n,.62),**v))
    return rows


def select(rows,mode):
    best = max((r for r in rows if r['mode']==mode),key=lambda r:r['best']/r['need'])
    v = 9.81*best['n']/60
    return dict(n=best['n'],phase=best['phase'],**{k:best[k]/best['need'] for k in
                ('best','linear','quiet','stress')},threshold=(v-best['stress'])/(v+best['stress']))


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',SOURCE,cycle.PREFIX,fit.FIT,Path(fit.__file__),
             Path(shape.__file__),Path(cycle.__file__),Path(replay.__file__),*run.sources()]
    data = []
    with run.runtime() as play,replay.recorder(SOURCE) as reader:
        for h in films.histories(files):
            w = observe(play,h)
            p = h[0]['p'][0]
            rows = grade(reader,p,w)
            item = dict(seed=h[0]['r']['seed'],models={k:x.tolist() for k,x in w.items()},
                    rows=rows,selected={k:select(rows,k) for k in NAMES})
            data.append(item)
            print(item['seed'],[(k,v['n'],round(v['quiet'],3),round(v['stress'],3))
                                  for k,v in item['selected'].items()],ref.job.cpu(),flush=True)
    with (ROOT/'results.json').open('x') as f:
        json.dump(dict(data=data,pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
