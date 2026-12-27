"""CL1692. Own-history replay under normal public films."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import response_drive as study
from .response_drive import ROOT,src,ref,comparison,run,fit,film,motor

MODES = ('erase','signed','size','reverse','fixed','reset','snapshot')


def commands(play,e,bank,w):
    origin = study.body(run.start(1)[0])
    bank[4:6] = run.start(2)
    before = bank[6:7].copy()
    values = []
    for i,mode in enumerate(MODES):
        diff = study.read(study.body(bank[i]),origin)
        if mode=='reverse':
            diff = -diff
        if mode=='erase':
            diff = 0.
        method = 'size' if mode=='size' else 'signed'
        values.append(study.gains(diff,method)@w[method])
    x,z = fit.baseline(e),study.design(e)
    batch = study.inputs(x,z,np.stack(values))
    p = e['p'][0]
    u,q = play(p,e,batch,bank)
    u[4:5],q[4:5] = play(p,e,batch[4:5],run.start(1),learning='fixed')
    u[6:7],q[6:7] = play(p,e,batch[6:7],before,learning='snapshot')
    bank[6:7] = before
    motor.check_commands(e,u)
    if e['panel'] in film.PANELS:
        np.testing.assert_array_equal(u[0],e['tape'])
    if not e['r']['offer']:
        for k in (1,2,3,5):
            np.testing.assert_array_equal(u[0],u[k])
    return u,q


def trial(play,sim,w,hist):
    bank = run.start(len(MODES))
    for e in hist:
        u,q = commands(play,e,bank,w)
        p,r = e['p'][0],e['r']
        def grade(t):
            return sim(study.timing.desynchronize(p,t),u,e['setup'])
        y = grade(0)
        if e['panel'] in film.PANELS:
            actual = y[0,y[0,:,3]>0,:5]
            np.testing.assert_allclose(actual,np.array(r['expected']).reshape(-1,5),atol=1.e-7,rtol=0)
        end = e['deadline']
        n = run.fit.prev.count(y,end)
        floor = np.min([n,*(run.fit.prev.count(grade(t),end) for t in (-6,6))],axis=0)
        active = [0]*len(MODES)
        if e['frames']:
            # Include the receipt of the last active request when present.
            active = fit.turns(q[:,r['start']:e['stop']+1]).tolist()
        yield dict(seed=r['seed'],offer=r['offer'],group=r['group'],level=p[109],
              hits=n.tolist(),floor=floor.tolist(),high=run.fit.prev.count(y,end,50).tolist(),
              turns=study.screen.movement(e,q),receipts=active,
              second=y[:,1,:5].tolist(),third=y[:,2,:5].tolist(),
              changed=(u!=u[0]).any((1,2)).tolist())


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__),Path(study.__file__),Path(fit.__file__),
             Path(comparison.__file__),*run.sources()]
    weights = {}
    for k in study.MODES:
        f = ROOT/f'{k}.json'
        files.append(f)
        out = json.loads(f.read_bytes())
        assert src.pins(list(map(Path,out['pins'])))==out['pins']
        weights[k] = np.asarray(out['weights'])
    data,stats = {},{}
    with (fit.runtime() as (play,sim),patch.multiple(comparison,commands=commands,MODES=MODES)):
        for panel,histories in study.streams(files):
            rows = [r for h in histories for r in trial(play,sim,weights,h)]
            data[panel] = rows
            stats[panel] = comparison.summarize(rows)
        stats['total'] = comparison.summarize(sum(data.values(),[]))
    for panel,s in stats.items():
        print(panel,[(k,v['hits'],v['high'],v['turns'],v['missed']) for k,v in s.items()])
    out = dict(rows=data,stats=stats,pins=src.pins(files),modes=MODES,cpu=ref.job.cpu())
    with (ROOT/'screen.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()
