"""CL1694. Decompose the lateral loss and bound the benefit of a pitch intervention."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import landing_access as old, response_drive as model
from .landing_access import ROOT,timing,trial,ref,law,src,run,fork,motor,fit

EDITS = np.array([[0,0,0]]+[(d*a).tolist() for a in np.vstack([np.ones(3),np.eye(3)])
                                  for d in range(-12,13,3) if d])


def oriented(_):
    original = motor.source()
    x = 'hits[7*count+2]=r;'
    y = 'hit[5]=-approach; hit[6]=apparent;'
    assert original.count(x)==original.count(y)==1
    return original.replace(x,'{ hits[7*count+2]=r; hits[7*count+5]=off[0]; hits[7*count+6]=off[1]; }').replace(
            y,'hit[5]=off[0]; hit[6]=off[1];')


def grade(e,sim,u,p):
    config = law.calibration('constant',p[109],2.,0.)
    y = sim(p,u,config)
    n = run.fit.prev.count(y,e['deadline'])
    return n,y


def probe(play,sim,e,state,record):
    p = np.array(e['r']['params'])
    d = model.read(model.body(state[0]),record['prior'])
    w = model.gains(d,'signed')@np.array(record['weights'])
    x = model.inputs(fit.baseline(e),model.design(e),w[None])[0]
    start = e['r']['start']
    k = e['cut']-start
    late = next((j for j,t in enumerate(e['frames']) if j>=k and t['choice']['originalH']<=-4.),len(x))
    out = dict(seed=e['r']['seed'],level=p[109])
    for label,i in (('start',0),('revision',k),('later',late)):
        batch = np.repeat(x[None],len(EDITS),axis=0)
        batch[:,i:i+4,2::11] += EDITS[:,None,:]
        m = np.repeat(state,len(batch),axis=0)
        u,q = play(p,e,batch,m)
        np.testing.assert_array_equal(u[0],e['tape'])
        motor.check_commands(e,u)
        n,y = grade(e,sim,u,p)
        actual = y[0,y[0,:,3]>0,:5]
        np.testing.assert_allclose(actual,np.array(e['r']['expected']).reshape(-1,5),atol=1.e-7,rtol=0)
        floor = np.minimum(n,np.minimum(*[grade(e,sim,u,timing.desynchronize(p,t))[0] for t in (-6,6)]))
        unique = np.sort(np.unique(u.reshape(len(u),-1),axis=0,return_index=True)[1])
        out[label] = dict(n=n.tolist(),floor=floor.tolist(),unique=unique.tolist(),
                         viable=[int(sum(floor[unique]>=j)) for j in (1,2,3)])
        if i==0:
            out['events'] = y[0,:5].tolist()
            for name,s in [('spin',slice(138,141)),('horizontal',slice(118,120))]:
                a = p.copy()
                a[s] = 0.
                out[name] = int(grade(e,sim,u[:1],a)[0][0])
    state[:] = m[:1]
    return out


def main():
    files = [ROOT/'AXES.md',ROOT/'results.json',model.ROOT/'signed.json',run.BASE,Path(__file__),
             Path(old.__file__),Path(model.__file__),Path(model.film.__file__),Path(fit.__file__),
             Path(motor.__file__),Path(law.__file__),*run.sources()]
    record = json.loads(files[2].read_bytes())
    b = json.loads(files[1].read_bytes())['rows']['revision']
    weight = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    rows = []
    with (run.runtime() as play,patch.object(law,'source',oriented),law.runtime(fork) as sim,
          patch.object(timing,'play',trial)):
        for g in range(4):
            path = trial.path(g,'signed')
            files.append(path)
            traces = json.loads(gzip.decompress(path.read_bytes()))[:-1]
            state = run.start(1)
            for r,z in zip(timing.capture(g,'signed'),traces,strict=True):
                e = model.film.example(r,z,'pilot',weight)
                d = probe(play,sim,e,state,record)
                rb = b[len(rows)]
                assert d['seed']==rb['seed'] and d['start']['n'][0]==rb['hits']
                np.testing.assert_allclose(d['events'][1+rb['hits']][:5],rb['miss'],atol=1.e-8)
                rows.append(d)
    for level in (False,True):
        batch = [r for r in rows if (r['level']>.7)==level]
        print(level,[sum(r[j] for r in batch) for j in ('spin','horizontal')],
              [[sum(max(r[k][j]) for r in batch) for j in ('n','floor')] for k in ('start','revision','later')])
    with (ROOT/'axes.json').open('x') as f:
        json.dump(dict(rows=rows,edits=EDITS.tolist(),pins=src.pins(files),cpu=ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
