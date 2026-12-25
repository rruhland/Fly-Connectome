"""CL1028. Identify the blade response once, and observe camera lag in later play."""
import json
from pathlib import Path
from statistics import mean
from time import process_time

import numpy as np

from . import session_clock as run, image_clock as lever
from .camera_carry_score import load,sim,score

ROOT = Path('artifacts/cl1028_play_clock')
SHIFTS = (0,0,12,18,18,9,0,-10,-14,-14,-7,0,0)
GRID = np.arange(15,86)
NAMES = ('learned','rigid','table','initial','fixed')


def observe(trace,shift,cut,cost):
    # Evaluator changes arrival at the camera interface, preserving every
    # actual exposure. A mark is usable only after delivery and processing.
    rows = [t for t in trace if t['obs']['now']<=cut]
    ticks = np.array([t['obs']['now'] for t in rows])
    z = np.array([t['encoder'] for t in rows])@lever.LEVER
    frames = [(s+shift*.001,y) for t in trace for s,y in t['obs']['frames']
              if y and s+shift*.001+cost<=ticks[-1]+1.e-10]
    return ticks,z,frames


def centered(v):
    return v-v.mean(axis=-1,keepdims=True)


def signals(ticks,z,frames):
    stamp = np.array([s for s,_ in frames])
    assert np.all(np.diff(stamp)>0) and stamp[-1]<=ticks[-1]
    face = np.array([v for _,v in frames])
    return stamp,centered(-face[:,1]*76/np.median(face[:,2])),np.diff(z,prepend=z[0])


def learn(data,anchor):
    ticks,z,frames = data
    if len(frames)<12:
        return np.zeros(8)
    stamp,y,dz = signals(*data)
    t = stamp-anchor*.001
    base = centered(np.interp(t,ticks,z))
    taps = [centered(np.interp(t-j/30,ticks,dz)) for j in range(8)]
    x = np.column_stack([base,*taps])
    # Estimate image magnification as a nuisance, carry only the causal filter.
    w = np.linalg.solve(x.T@x+np.diag([100.]+[9.]*8),x.T@(y-base))
    return w[1:]/np.clip(1+w[0],.75,1.25)


def read(data,anchor,taps,bank):
    ticks,z,frames = data
    defaults = dict(learned=anchor,rigid=anchor,table=anchor,initial=anchor,fixed=50.)
    if len(frames)<5:
        return defaults
    stamp,y,dz = signals(*data)
    times = stamp[None,:]-.001*GRID[:,None]
    prior = ((GRID-anchor)/15)**2
    def cost(h):
        expected = z+np.convolve(dz,h)[:len(z)]
        p = centered(np.interp(times,ticks,expected))
        scale = np.clip(p@y/np.maximum((p*p).sum(axis=1),1.e-10),.75,1.25)
        return ((y-p*scale[:,None])**2).sum(axis=1)
    def fit(filters):
        losses = np.array([cost(h) for h in filters])
        return int(GRID[np.argmin(losses.min(axis=0)+prior)])
    defaults.update(learned=fit([taps]),rigid=fit([[0.]]),table=fit(bank))
    return defaults


def assess(rows,field):
    return {k:mean(abs(r[field][k]-r['age']) for r in rows) for k in NAMES}


def grade(data):
    def summary(rows):
        released = [r for r in rows if 0<r['j']<12]
        return dict(**{k:assess(released,k) for k in ('start','half','one','end')},
                    held=assess([r for r in rows if r['j']==12],'end'),
                    groups=[assess([r for r in released if r['g']==g],'end') for g in range(4)],
                    omit=[assess([r for r in released if r['g']!=g],'end') for g in range(4)])
    a,b = [summary(data[k]) for k in ('moving','constant')]
    end = a['end']
    checks = dict(accuracy=end['learned']<min(6,end['initial']),
                  motion=end['learned']<min(end['rigid'],end['table']),
                  omit=all(r['learned']<r['initial'] for r in a['omit']),
                  stable=b['end']['learned']<=b['end']['initial']+2,
                  carry=a['start']['learned']<a['start']['initial'])
    return dict(moving=a,constant=b,checks=checks)


def main():
    begin = process_time()
    cal = run.play.job.pair.host.CAL
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path(lever.__file__),lever.PRIOR,cal}
    old = load(run.ROOT/'results.json',files)
    files.update(map(Path,old['pins']))
    bank = json.loads(lever.PRIOR.read_text())
    cost = json.loads(cal.read_text())['cutoff_ms']*.001
    data,models = dict(moving=[],constant=[]),[]
    for g in range(4):
        rows = sim.play.read(run.path(g))
        anchor = rows[0]['delay_ms']
        taps = learn(observe(rows[0]['trace'],0,2.,cost),anchor)
        models.append(taps.tolist())
        for name,dest in data.items():
            start = dict.fromkeys(NAMES,anchor)
            start['fixed'] = 50.
            for j,(r,step) in enumerate(zip(rows,SHIFTS,strict=True)):
                shift = step*(-1)**g if name=='moving' else 0.
                pred = {}
                for key,cut in [('half',.5),('one',1.),('end',2.)]:
                    obs = observe(r['trace'],shift,cut,cost)
                    pred[key] = read(obs,anchor,taps,bank) if j else start
                dest.append(dict(g=g,j=j,seed=r['seed'],age=old['clocks'][g]['actual']+shift,
                                 start=start,**pred,n=len(obs[2])))
                start = pred['end']
    result = dict(data=data,models=models,**grade(data),cpu=process_time()-begin,
                  pins={str(p):score.base.digest(p) for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    for k in data:
        print(k,{f:v for f,v in result[k].items() if f!='omit'})
    print(result['checks'],result['cpu'])


if __name__=='__main__':
    main()
