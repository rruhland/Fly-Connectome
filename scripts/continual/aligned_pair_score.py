"""CL1580. Same-camera action choices at all ordinary strokes and the first per game."""
import json
from pathlib import Path
from time import process_time

import numpy as np

from .aligned_pair_native import archive,ROOT


def compact(r):
    n = min(r['steps'])
    u = np.asarray(r['rates'])[:,:n-1]
    q = np.asarray(r['q'])[:,:n]
    diff = np.flatnonzero((u[0]!=u[1]).any(axis=1))
    if len(diff):
        np.testing.assert_array_equal(q[0,:diff[0]+1],q[1,:diff[0]+1])
    return dict({k:r[k] for k in ('panel','game','id','leg','ms','hit','wins')},
            first=int(diff[0]) if len(diff) else None,
            command=abs(np.diff(u,axis=1)).sum((1,2)).tolist(),
            velocity=(60*abs(np.diff(q,n=2,axis=1)).sum((1,2))).tolist())


def summarize(rows):
    wins = np.array([r['wins'] for r in rows])
    stable = wins.all(1)
    nominal = wins[:,0]
    ms = np.array([r['ms'] for r in rows])
    return dict(n=len(rows),legal=wins.sum(0).tolist(),stable=stable.sum(0).tolist(),
        hit=np.array([r['hit'] for r in rows]).sum(0).tolist(),
        saved=int(sum(~nominal[:,0]&nominal[:,1])),lost=int(sum(nominal[:,0]&~nominal[:,1])),
        stable_new=int(sum(~stable[:,0]&stable[:,1])),stable_lost=int(sum(stable[:,0]&~stable[:,1])),
        changed=sum(r['first'] is not None for r in rows),onset=sum(r['first']==0 for r in rows),
        ms=np.percentile(ms,[50,99,100],axis=0).tolist(),late=(ms>1000/60).sum(0).tolist(),
        **{k:np.mean([r[k] for r in rows],axis=0).tolist() for k in ('command','velocity')})


def group(rows):
    ordinary = [r for r in rows if r['leg']]
    first = {}
    for r in ordinary:
        first.setdefault((r['panel'],r['game']),r)
    return dict(opening=summarize([r for r in rows if not r['leg']]),
                ordinary=summarize(ordinary),first=summarize(list(first.values())))


def run():
    start = process_time()
    source = ROOT/'trials.json.gz'
    data = archive.read(source)
    assert all(archive.digest(k)==v for k,v in data['pins'].items())
    rows = [compact(r) for r in sorted(data['rows'],key=lambda r:(r['panel'],r['game'],r['leg']))]
    stats = dict(all=group(rows))
    for k in (909,914,1102):
        stats[str(k)] = group([r for r in rows if r['panel']==k])
    for k,v in stats.items():
        print(k,[(name,m['n'],m['legal'][0],m['stable'],m['saved'],m['lost']) for name,m in v.items()])
    files = {Path(__file__),Path(archive.__file__),source}
    pins = {str(f.resolve().relative_to(Path.cwd())):archive.digest(f) for f in files}
    result = dict(stats=stats,rows=rows,pins=pins,cpu=process_time()-start,native_cpu=data['cpu'])
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['native_cpu'],result['cpu'])


if __name__=='__main__':
    run()
