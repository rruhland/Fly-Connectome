"""CL1583 follow-up. Align the limit switch to the perturbed phase."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import position_motor_score as prior
from .position_motor_score import ROOT,fit,OFFSETS


def issue(e,w):
    out = np.repeat(e['tape'][None],3,axis=0)
    k,end,o = e['cut'],e['stop'],e['origin']
    if k>=end:
        return out
    for index,shift in enumerate(OFFSETS):
        u = out[index,k-1,1:4]-o
        v = u-(out[index,k-2,1:4]-o)
        for j,h in enumerate(e['h']+shift):
            target = fit.basis(np.asarray(h))@(w@e['x'].T)
            limit = 4 if h<=0 else 7
            d = fit.step(target,u,v,o,limit)
            assert abs(d-v).max()<=limit and abs(d).max()<=8
            v,u = d,u+d
            out[index,k+j,1:4] = u+o
        out[index,end:,1:4] = u+o
    assert abs(out).max()<=34 and abs(out[:,:,1:4]-o).max()<=34
    return out


def main():
    trained = ROOT/'fit.json'
    results = ROOT/'results.json.gz'
    weights = np.array(json.loads(trained.read_bytes())['learned']).reshape(-1,fit.N)
    files = [Path(__file__),trained,results,ROOT/'CLOCK.md',Path(fit.__file__),Path(prior.__file__)]
    records = json.loads(gzip.decompress(results.read_bytes()))
    rows = []
    with fit.law.runtime(fit.fork) as sim:
        cases = [e for screen in (False,True) for e in fit.dataset(files,screen)]
        for e,r in zip(cases,records['rows'],strict=True):
            assert e['r']['seed']==r['seed'] and e['panel']==r['panel']
            old = fit.issue(e,[weights])[0]
            updated = issue(e,weights)
            np.testing.assert_array_equal(updated[0],old[0])
            tapes = np.stack([prior.original(e),updated])
            y = fit.evaluate(sim,e,tapes)
            arms = {}
            for k,a,h in zip(('original','learned'),tapes,y,strict=True):
                hits = fit.prev.count(h,e['deadline']).tolist()
                assert hits[0]==r['table'][k]['hits'][0]
                if k=='original':
                    assert hits==r['table'][k]['hits']
                arms[k] = dict(hits=hits,gap=int(abs(a[1:]-a[0]).max()))
            rows.append(dict(panel=r['panel'],seed=r['seed'],available='x' in e,
                      different=(old!=updated).any((1,2)).tolist(),**arms))
    for panel in ('practice','constant','both'):
        for k in ('original','learned'):
            a = [r for r in rows if (r['panel'].startswith('CL') if panel=='practice' else r['panel']==panel)]
            s = np.array([r[k]['hits'] for r in a])
            print(panel,k,s.sum(0),s.min(1).sum(),np.quantile([r[k]['gap'] for r in a if r['available']],[.5,.9,1]),
                  sum(any(r['different']) for r in a))
    with (ROOT/'clock.json').open('x') as f:
        json.dump(dict(pins=fit.src.pins(files),rows=rows,cpu=fit.ref.job.cpu()),f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
