"""CL1405. Screen four room controls and the table prior on the same starts."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
import numpy as np
from . import travel_room as study
from .travel_room import ROOT, MODEL, room, PRIOR, fork, source, model
from .pending_motion import base

ORDER = ('original','known','blind','neutral','frozen')


def probe(test,r,policy,condition):
    p = np.array(r['params'])
    limits = room.edges(p[111:114],condition)
    known,blind = [np.array(policy[k]['w']) for k in ('known','blind')]
    actions = [study.direct(np.stack([study.BASE,known]),r,limits),
               study.direct(np.stack([blind,known]),r,limits,False),
               study.direct(known[None],dict(r,response=PRIOR[:,:3].sum(1)),limits)]
    u = np.concatenate(actions)
    if condition=='original':
        np.testing.assert_array_equal(u[0],r['commands'][0])
    assert abs(u-p[110:115]).max()<=34 and abs(np.diff(u,axis=1)).max()<=8
    out = test(p,u)
    v,z = out[:,1:,:2].transpose(2,0,1)
    counts = [np.cumprod((v>.05)&(z>=mm/1000),axis=1).sum(1).tolist() for mm in range(35,56,5)]
    return dict(seed=r['seed'],level=r['level'],offer=r['offer'],runs=counts[2],levels=counts,
                costs=model.costs(u,(r,p)).tolist(),contacts=out[:,:5].tolist())


def main():
    t = process_time()
    data = json.loads(MODEL.read_text())
    files = {Path(__file__),MODEL,*map(Path,data['pins'])}
    ref = json.loads((room.ROOT/'results.json').read_text())
    sets = {}
    with fork.runtime() as test:
        for name in source.play.GROUPS:
            items = [r for r in json.loads(source.DATA.read_text())['rows'] if 'params' in r and r['history']==name]
            assert len(items)==31 and all(r['seed'] not in data['training'] for r in items)
            for j,condition in enumerate(room.BOUNDS):
                rows = [probe(test,r,data['policies'],condition) for r in items]
                assert [r['runs'][0] for r in rows]==[r['runs'][j][1] for r in ref['groups'][name]['rows']]
                s = base.screen.statistics(rows)
                sets[name+'_'+condition] = dict(rows=rows,stats=s)
                print(name,condition,s['hits'],s['triples'],s['better'],s['worse'],np.round(s['costs'],2)[:,0])
    result = dict(order=ORDER,sets=sets,cpu=process_time()-t,
                  pins={str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in files})
    (ROOT/'results.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['cpu'])


if __name__=='__main__':
    main()
