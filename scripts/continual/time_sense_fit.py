"""CL1823. Train with consequences from issued movements on older development films."""
import json
from pathlib import Path
import sys

import numpy as np

from . import time_sense as policy, cycle_feedback_fit as fitness
from . import cycle_feedback_data as data, landing_play as player
from .cycle_feedback_data import cpu, fit, common, engine, pins

ROOT = Path('artifacts/cl1823_time_sense')
FIT = ROOT/'fit.json'
LAND = np.asarray(json.loads(player.FIT.read_bytes())['w'])[None]


def read(h,speed,ratio,origin):
    return engine.run.fit.input_vector(h,speed,np.full(3,.45),ratio,origin,ratio!=.55)@engine.BASE


def features(e):
    x = e['x0']
    b = player.fit.basis(e)
    side = player.fit.projection(e['frames'])
    e.update(landing=player.fit.apply(e,x,b,side,LAND)[0],
             trend=policy.design(e['frames'],e['origin'],read),
             times=[fit.timing.desynchronize(e['p'][0],k) for k in (0,-6,6)])
    return e


def inputs():
    return data.inputs()|{Path(__file__),Path(policy.__file__),Path(player.fit.__file__),
           Path(fitness.__file__),Path(data.__file__),player.FIT,ROOT/'PROTOCOL.md'}


def sample(panel,files,play,sim):
    for f,r,clock in data.examples(panel,files):
        if f is None:
            continue
        e = data.prepare(panel,f,r)
        data.verify(e,r,play,sim)
        yield features(e)


def score(batch,w,play,sim):
    raw,counts = [],[]
    for e in batch:
        x = policy.values(e['landing'],e['trend'],w)
        cmds,q = play(e['p'][0],e,x,np.repeat(e['state'][None],len(w),axis=0))
        common.validate(e,cmds)
        h = np.stack([sim(p,cmds,e['setup']) for p in e['times']])
        value,n = fitness.reward(h,e['deadline'])
        cost = common.base.motion.motion(e,q,cmds)[0]
        raw.append(value-.54*(cost-cost[0]))
        counts.append(n)
    return np.mean(raw,axis=0)-.002*(w*w).mean((1,2)),np.sum(counts,axis=0)


def train(batch,play,sim,limited):
    best = avg = np.zeros(policy.SIZE)
    scale = np.full(policy.SIZE,.47)
    rng = np.random.default_rng(1823001)
    log = []
    for k in range(24):
        change = scale*rng.normal(size=(16,*policy.SIZE))
        w = np.concatenate(([np.zeros_like(best),best,avg],avg+change,avg-change)).clip(-1.35,1.35)
        if limited:
            w = policy.erase(w)
        v,n = score(batch,w,play,sim)
        order = np.argsort(-v,kind='stable')
        elite = w[order[:6]]
        best = w[order[0]]
        avg = avg*.30+.70*elite.mean(axis=0)
        scale = np.maximum(.025,scale*.42+.58*elite.std(axis=0))
        row = dict(k=k,ref=int(n[0]),n=int(n[order[0]]),value=float(v[order[0]]))
        print(limited,row,cpu(),flush=True)
        log.append(row)
    return dict(w=best,log=log)


def main():
    files = inputs()
    with engine.runtime() as (play,sim):
        batch = [e for j in data.FIRST for e in sample(j,files,play,sim)]
        assert len(batch)==80
        use = [e for e in batch if e['r']['start'] is not None]
        result = {k:train(use,play,sim,k=='restricted') for k in ('full','restricted')}
    result.update(n=len(use),pins=pins(files),cpu=cpu())
    with FIT.open('x') as f:
        json.dump(result,f,allow_nan=False,default=lambda z:z.tolist())
        f.write('\n')


if __name__=='__main__':
    main()
