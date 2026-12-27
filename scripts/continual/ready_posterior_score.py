"""CL1850. Prepared vs unprepared first movements, changes and restorations."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import arm_kernel_action as action, arm_kernel_score as films
from . import response_library_score as past,ready_posterior as observer
from .response_library_score import sim,prior

ROOT = Path("artifacts/cl1850_ready_posterior")
LIB = past.ROOT/'results.json.gz'
FILM = Path('artifacts/cl1840_kernel_recall/results.json.gz')
ROLES = ('full','erase','single','last','independent','wrong','narrow','random')


def setup(models):
    return {k:observer.Prepared(models[k] if k in ('narrow','random') else models['broad'],
                                'full' if k in ('wrong','narrow','random') else k) for k in ROLES}


def forecast(players,prep,other,u,q):
    for k,v in players.items():
        v.preparation = other if k=='wrong' else prep
    d = past.movement(players,u,q)
    return dict(first=d['two']['first'][:-1],early=d['two']['early'][:-1],
                one=d['one']['early'][:-1],full=d['two']['all'][:-1],
                p=d['p'][:5,:-1],belief=players['full'].posterior)


def measured(r):
    prep = films.preparation(r)
    x = np.diff(prep.u,axis=0,prepend=prep.initial[None])
    return x,prep.q[1:]-prep.q[0]


def replay(data,models,preparations):
    rng = np.random.default_rng(sim.SEED+1)
    _,evaluation = sim.requests()
    rows = []
    for g,group in enumerate(data):
        a,b = sim.hidden(rng,g%2),sim.hidden(rng,1-g%2)
        indices = iter(rng.choice(len(evaluation),3,replace=False))
        players = setup(models)
        for j,(record,play) in enumerate(zip(group,(1,0,0,1,1,0),strict=True)):
            u = evaluation[next(indices)][1] if play else sim.random_path(rng)
            np.testing.assert_array_equal(u,record['u'])
            current,other = (b,a) if j in (2,3) else (a,b)
            q = sim.test_motion(current,u)
            np.testing.assert_array_equal(q,record['q'])
            x,_ = preparations[(g+j)%18]
            correct = x,sim.test_motion(current,x)[1:]
            wrong = x,sim.test_motion(other,x)[1:]
            d = forecast(players,correct,wrong,u,q)
            np.testing.assert_allclose(d['early'][1],record['two']['early'][0],atol=1.e-9)
            rows.append(dict(g=g,j=j,**d))
    return rows


def panel(name,models,source,inputs):
    groups,width = films.SIZE[name]
    rows = []
    for g in range(groups):
        players = setup(models)
        for j in range(width):
            i = g*width+j
            r = inputs[i]
            m = films.move(r)
            if m is None:
                continue
            x = np.diff(m.u,axis=0,prepend=m.initial[None])
            d = forecast(players,measured(r),measured(inputs[(i+width)%len(inputs)]),x,m.q)
            baseline = source[i]['errors']
            comparators = [np.mean([e[1] for e in baseline[role] if e[1] is not None])
                           for role in ('ready','selected')]
            rows.append(dict(g=g,j=j,**d,prior=comparators,seed=r['seed']))
    return rows


def summarize(rows,width):
    result = {}
    for key,slots in dict(first=[0],change=[width//2],back=[width-1] if width!=0 else [4],
                          repeats=[1,2,4] if width==6 else [1],
                          familiar=[1,2,4,5] if width==6 else [1,3]).items():
        if width==0:
            slots = dict(first=[0],change=[2],back=[4],repeats=[1,3,5],familiar=[1,3,4,5])[key]
        batch = [r for r in rows if r['j'] in slots]
        a = np.stack([r['early'] for r in batch])
        advantage = a-a[:,:1]
        groups = sorted({r['g'] for r in batch})
        omit = [advantage[[r['g']!=g for r in batch]].mean(0) for g in groups]
        result[key] = dict(n=len(batch),omit=np.min(omit,axis=0),
                           **{k:np.mean([r[k] for r in batch],0) for k in ('first','early','one','full','belief','prior')
                              if k in batch[0]})
    return result


def main():
    files = [LIB,FILM,ROOT/'PROTOCOL.md',Path(__file__),
             *(Path(v.__file__) for v in (observer,past,past.model,sim,prior,action,films))]
    data = json.loads(gzip.decompress(LIB.read_bytes()))
    models = {k:np.asarray(v) for k,v in data['models'].items()}
    source = json.loads(gzip.decompress(FILM.read_bytes()))['panels']
    archives = {k:[action.read(k,j,files) for j in range(n*w)] for k,(n,w) in action.SIZE.items()}
    preparations = [measured(r) for r in archives['varied'][:18]]
    rows = dict(sim=replay(data['sim']['rows'],models,preparations))
    for k,records in archives.items():
        rows[k] = panel(k,models,source[k]['rows'],records)
    print(ROLES)
    stats = {}
    for k,results in rows.items():
        stats[k] = summarize(results,action.SIZE[k][1] if k!='sim' else 0)
        for part,r in stats[k].items():
            print(k,part,np.round(r['early'],3),np.round(r.get('prior',[]),3),flush=True)
    prior.write(ROOT/'results.json.gz',dict(pins=prior.util.pins(files),cpu=process_time(),
                                             roles=ROLES,rows=rows,stats=stats))


if __name__=='__main__':
    main()
